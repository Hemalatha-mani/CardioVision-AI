import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from model import CardioVisionUNet


# Model settings
PATCH_SIZE = 256
STRIDE = 128
THRESHOLD = 0.5

MODEL_PATH = Path("models/best_model.pth")


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


_MODEL_CACHE = None


def load_model():
    global _MODEL_CACHE

    # Reuse the already-loaded model
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    device = get_device()

    model = CardioVisionUNet(
        in_channels=1,
        out_channels=1,
        base_channels=16
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(device)
    model.eval()

    _MODEL_CACHE = (model, device)

    del checkpoint

    print("CardioVision AI model loaded and cached.")

    return _MODEL_CACHE



    


def read_ct(path):
    path = Path(path)

    if path.is_dir():
        series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(path))

        if not series_ids:
            raise ValueError("No DICOM series found in this folder.")

        if len(series_ids) > 1:
            print("Warning: Multiple DICOM series found. Using the first.")

        filenames = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
            str(path), series_ids[0]
        )

        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(filenames)
        image = reader.Execute()

    elif path.is_file():
        image = sitk.ReadImage(str(path))

    else:
        raise FileNotFoundError(f"CT input not found: {path}")

    if image.GetDimension() != 3:
        raise ValueError("Please provide a 3D CT volume.")

    return image


def get_positions(length):
    if length < PATCH_SIZE:
        raise ValueError("Image dimension is smaller than patch size.")

    positions = list(
        range(0, length - PATCH_SIZE + 1, STRIDE)
    )

    final_position = length - PATCH_SIZE

    if positions[-1] != final_position:
        positions.append(final_position)

    return positions


def predict_slice(model, device, image_slice, batch_size=8):
    height, width = image_slice.shape

    # Pad small images to at least 256 x 256
    padded = np.pad(
        image_slice,
        (
            (0, max(0, PATCH_SIZE - height)),
            (0, max(0, PATCH_SIZE - width))
        ),
        mode="edge"
    )

    padded_height, padded_width = padded.shape

    y_positions = get_positions(padded_height)
    x_positions = get_positions(padded_width)

    patches = []
    coordinates = []

    for y in y_positions:
        for x in x_positions:
            patch = padded[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            patches.append(patch)
            coordinates.append((y, x))

    probability_sum = np.zeros(
        (padded_height, padded_width),
        dtype=np.float32
    )

    count_map = np.zeros_like(probability_sum)

    with torch.inference_mode():
        for start in range(0, len(patches), batch_size):
            batch_patches = patches[start:start + batch_size]

            batch = np.stack(batch_patches).astype(np.float32)

            tensor = torch.from_numpy(batch).unsqueeze(1).to(device)

            logits = model(tensor)
            probabilities = torch.sigmoid(logits)

            predictions = probabilities.squeeze(1).cpu().numpy()

            for i, prediction in enumerate(predictions):
                y, x = coordinates[start + i]

                probability_sum[
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ] += prediction

                count_map[
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ] += 1

    probability_map = probability_sum / np.maximum(count_map, 1)

    # Remove padding
    return probability_map[:height, :width]


def predict_volume(input_path, output_path, threshold=THRESHOLD):
    print("Loading trained CardioVision AI model...")

    model, device = load_model()

    print("Model loaded on:", device)

    print("Reading CT volume...")
    ct_image = read_ct(input_path)

    ct_array = sitk.GetArrayFromImage(ct_image).astype(np.float32)

    print("CT shape (Z, Y, X):", ct_array.shape)

    # Match training preprocessing
    ct_array = np.clip(ct_array, -1000, 1000)
    ct_array = (ct_array + 1000.0) / 2000.0

    depth, height, width = ct_array.shape

    segmentation = np.zeros(
        (depth, height, width),
        dtype=np.uint8
    )

    for z in range(depth):
        print(f"Processing slice {z + 1}/{depth}")

        probability_map = predict_slice(
            model,
            device,
            ct_array[z]
        )

        segmentation[z] = (
            probability_map >= threshold
        ).astype(np.uint8)

    # Preserve original CT geometry
    output_image = sitk.GetImageFromArray(segmentation)
    output_image.CopyInformation(ct_image)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sitk.WriteImage(output_image, str(output_path))
    # Verify saved segmentation
    saved_image = sitk.ReadImage(output_path)
    saved_array = sitk.GetArrayFromImage(saved_image)

    print("Saved segmentation shape:", saved_array.shape)
    print("Saved segmentation unique values:", np.unique(saved_array))
    print("Saved foreground voxels:", np.count_nonzero(saved_array))

    print("\nPREDICTION COMPLETED")
    print("====================")
    print("Output:", output_path)
    print("Device:", device)
    print("Threshold:", threshold)
    print("Foreground voxels:", int(segmentation.sum()))
    print("Output shape:", segmentation.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CardioVision AI CT segmentation"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="3D NIfTI file or DICOM series folder"
    )

    parser.add_argument(
        "--output",
        default="results/predicted_segmentation.nii.gz"
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD
    )

    args = parser.parse_args()

    if not 0 < args.threshold < 1:
        parser.error("Threshold must be between 0 and 1.")

    predict_volume(
        args.input,
        args.output,
        args.threshold
    )
