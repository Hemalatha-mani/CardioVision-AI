
import os
import io
import csv
import uuid
import zipfile
import tempfile
from pathlib import Path
from datetime import datetime

import streamlit as st
import numpy as np
import SimpleITK as sitk
from PIL import Image

from sqlalchemy import select, func
from sqlalchemy.exc import IntegrityError

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CardioVision AI",
    page_icon="💗",
    layout="wide",
)


# --------------------------------------------------
# CARDIOVISION AI - PROFESSIONAL UI THEME
# --------------------------------------------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background: #f4f7fc;
    color: #172b4d;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102a43, #183b56);
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

/* Main headings */
h1 {
    color: #123b60 !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #174a70 !important;
    font-weight: 700 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2eaf3;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 3px 12px rgba(20, 55, 90, 0.06);
}

[data-testid="stMetricLabel"] {
    color: #60758b !important;
}

[data-testid="stMetricValue"] {
    color: #1261a0 !important;
    font-weight: 800;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: #1769aa;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 0.55rem 1.2rem;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #0e4f85;
    color: white;
    border: none;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    border-radius: 9px;
    border: 1px solid #d5e0ec;
    background: #ffffff;
}

/* Select boxes */
.stSelectbox > div > div {
    border-radius: 9px;
}

/* Expanders */
.streamlit-expanderHeader {
    background: #ffffff;
    border-radius: 10px;
    font-weight: 600;
}

/* Information messages */
[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Data frames */
[data-testid="stDataFrame"] {
    border-radius: 12px;
}

/* Dividers */
hr {
    border-color: #dce6f0;
}

/* Hide Streamlit footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATABASE SECRETS
# --------------------------------------------------

DB_KEYS = [
    "DB_HOST",
    "DB_PORT",
    "DB_NAME",
    "DB_USER",
    "DB_PASSWORD",
]

try:
    for key in DB_KEYS:
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

from database import Patient, AnalysisHistory, init_db, get_session
from predict import predict_volume

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

MODEL_PATH = BASE_DIR / "models" / "best_model.pth"

# --------------------------------------------------
# DATABASE INITIALIZATION
# --------------------------------------------------

@st.cache_resource
def initialize_database():
    return init_db()


try:
    initialize_database()
    DATABASE_READY = True
except Exception as error:
    DATABASE_READY = False
    DATABASE_ERROR = str(error)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_patients():
    with get_session() as session:
        return session.scalars(
            select(Patient).order_by(Patient.created_at.desc())
        ).all()


def get_analyses():
    with get_session() as session:
        records = session.scalars(
            select(AnalysisHistory).order_by(
                AnalysisHistory.created_at.desc()
            )
        ).all()

        result = []

        for item in records:
            result.append({
                "id": item.id,
                "patient_id": item.patient.patient_id,
                "patient_name": item.patient.full_name,
                "scan_filename": item.scan_filename,
                "output_filename": item.output_filename,
                "threshold": item.threshold,
                "status": item.status,
                "error_message": item.error_message,
                "created_at": item.created_at,
            })

        return result


def safe_extract_zip(zip_file, destination):
    destination = Path(destination).resolve()

    with zipfile.ZipFile(zip_file, "r") as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()

            if not str(target).startswith(str(destination) + os.sep):
                raise ValueError("Invalid ZIP contents detected.")

        archive.extractall(destination)


def find_dicom_folder(root_folder):
    for root, directories, files in os.walk(root_folder):
        series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(root)

        if series_ids:
            return root, series_ids[0]

    return None, None


def create_slice_image(ct_slice, mask_slice):
    ct_window = np.clip(
        ct_slice.astype(np.float32),
        -200,
        800,
    )

    grayscale = (
        (ct_window + 200) / 1000 * 255
    ).astype(np.uint8)

    rgb_image = np.stack([grayscale] * 3, axis=-1)

    mask = mask_slice > 0

    rgb_image[mask] = (
        0.5 * rgb_image[mask]
        + 0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    return Image.fromarray(rgb_image)


def load_viewer_arrays(analysis_id, output_filename):
    output_path = RESULTS_DIR / Path(output_filename).name
    ct_path = RESULTS_DIR / f"ct_{analysis_id}.nii.gz"

    if not output_path.is_file():
        raise FileNotFoundError("Segmentation file is unavailable.")

    if not ct_path.is_file():
        raise FileNotFoundError("Original CT file is unavailable.")

    segmentation = sitk.ReadImage(str(output_path))
    original_ct = sitk.ReadImage(str(ct_path))

    seg_array = sitk.GetArrayFromImage(segmentation)
    ct_array = sitk.GetArrayFromImage(original_ct)

    if seg_array.shape != ct_array.shape:
        raise ValueError("CT and segmentation dimensions do not match.")

    return ct_array, seg_array


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("💗 CardioVision AI")
st.sidebar.caption("AI-powered coronary CT analysis")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Patients",
        "AI Analysis",
        "Analysis History",
        "Reports",
        "About",
    ],
)

st.sidebar.divider()

st.sidebar.caption(
    "Experimental coronary segmentation"
)

st.sidebar.warning(
    "Not clinically validated. Not intended for diagnosis."
)

if not DATABASE_READY:
    st.error(
        "Database connection failed. Please check your "
        "Streamlit Secrets and Neon PostgreSQL connection."
    )
    st.code(DATABASE_ERROR)
    st.stop()


# ==================================================
# 1. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.title("CardioVision AI Dashboard")

    st.write(
        "Welcome to CardioVision AI, an experimental "
        "coronary CT segmentation platform."
    )

    with get_session() as session:
        total_patients = session.scalar(
            select(func.count()).select_from(Patient)
        )

        total_analyses = session.scalar(
            select(func.count()).select_from(AnalysisHistory)
        )

        completed = session.scalar(
            select(func.count()).select_from(AnalysisHistory)
            .where(AnalysisHistory.status == "Completed")
        )

        failed = session.scalar(
            select(func.count()).select_from(AnalysisHistory)
            .where(AnalysisHistory.status == "Failed")
        )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Patients", total_patients or 0)
    col2.metric("Total Analyses", total_analyses or 0)
    col3.metric("Completed", completed or 0)
    col4.metric("Failed", failed or 0)

    st.divider()

    st.subheader("Recent Analysis History")

    history = get_analyses()

    if history:
        for item in history[:5]:
            st.write(
                f"**{item['patient_name']}** — "
                f"{item['scan_filename']} — "
                f"{item['status']}"
            )
    else:
        st.info("No analysis records available yet.")

    st.divider()

    st.subheader("Quick Navigation")

    st.write(
        "Use the sidebar to manage patients, upload CT scans, "
        "view previous analyses and generate reports."
    )


# ==================================================
# 2. PATIENTS
# ==================================================

elif page == "Patients":

    st.title("Patient Management")

    st.subheader("Register New Patient")

    with st.form("add_patient_form"):

        col1, col2 = st.columns(2)

        with col1:
            patient_id = st.text_input("Patient ID")
            full_name = st.text_input("Full Name")
            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=25,
            )
            gender = st.selectbox(
                "Gender",
                ["Female", "Male", "Other"],
            )

        with col2:
            phone = st.text_input("Phone Number")
            doctor_name = st.text_input("Doctor Name")
            clinical_notes = st.text_area("Clinical Notes")

        submitted = st.form_submit_button(
            "Add Patient",
            use_container_width=True,
        )

        if submitted:

            if not patient_id.strip() or not full_name.strip():
                st.error("Patient ID and name are required.")

            else:
                try:
                    with get_session() as session:

                        patient = Patient(
                            patient_id=patient_id.strip(),
                            full_name=full_name.strip(),
                            age=int(age),
                            gender=gender,
                            phone=phone.strip(),
                            doctor_name=doctor_name.strip(),
                            clinical_notes=clinical_notes.strip(),
                        )

                        session.add(patient)
                        session.commit()

                    st.success("Patient added successfully.")
                    st.rerun()

                except IntegrityError:
                    st.error("This Patient ID already exists.")

                except Exception as error:
                    st.error(f"Unable to add patient: {error}")

    st.divider()

    st.subheader("Registered Patients")

    patients = get_patients()

    if not patients:
        st.info("No patients registered yet.")

    else:
        for patient in patients:

            with st.expander(
                f"{patient.patient_id} — {patient.full_name}"
            ):

                st.write(f"**Age:** {patient.age}")
                st.write(f"**Gender:** {patient.gender}")
                st.write(f"**Phone:** {patient.phone or 'N/A'}")
                st.write(
                    f"**Doctor:** {patient.doctor_name or 'N/A'}"
                )
                st.write(
                    f"**Clinical Notes:** "
                    f"{patient.clinical_notes or 'N/A'}"
                )

                with st.form(
                    f"edit_patient_{patient.id}"
                ):

                    st.write("Edit Patient Details")

                    new_name = st.text_input(
                        "Full Name",
                        value=patient.full_name,
                        key=f"name_{patient.id}",
                    )

                    new_age = st.number_input(
                        "Age",
                        min_value=1,
                        max_value=120,
                        value=patient.age,
                        key=f"age_{patient.id}",
                    )

                    new_gender = st.selectbox(
                        "Gender",
                        ["Female", "Male", "Other"],
                        index=(
                            ["Female", "Male", "Other"].index(
                                patient.gender
                            )
                            if patient.gender in
                            ["Female", "Male", "Other"]
                            else 0
                        ),
                        key=f"gender_{patient.id}",
                    )

                    new_phone = st.text_input(
                        "Phone",
                        value=patient.phone or "",
                        key=f"phone_{patient.id}",
                    )

                    new_doctor = st.text_input(
                        "Doctor Name",
                        value=patient.doctor_name or "",
                        key=f"doctor_{patient.id}",
                    )

                    new_notes = st.text_area(
                        "Clinical Notes",
                        value=patient.clinical_notes or "",
                        key=f"notes_{patient.id}",
                    )

                    update_clicked = st.form_submit_button(
                        "Update Patient"
                    )

                    if update_clicked:

                        if not new_name.strip():
                            st.error("Name is required.")

                        else:
                            try:
                                with get_session() as session:

                                    record = session.get(
                                        Patient,
                                        patient.id,
                                    )

                                    record.full_name = new_name.strip()
                                    record.age = int(new_age)
                                    record.gender = new_gender
                                    record.phone = new_phone.strip()
                                    record.doctor_name = new_doctor.strip()
                                    record.clinical_notes = new_notes.strip()

                                    session.commit()

                                st.success("Patient updated.")
                                st.rerun()

                            except Exception as error:
                                st.error(str(error))

                if st.button(
                    "Delete Patient",
                    key=f"delete_patient_{patient.id}",
                ):

                    try:
                        with get_session() as session:

                            record = session.get(
                                Patient,
                                patient.id,
                            )

                            if record:
                                session.delete(record)
                                session.commit()

                        st.success("Patient deleted.")
                        st.rerun()

                    except Exception as error:
                        st.error(f"Unable to delete patient: {error}")


# ==================================================
# 3. AI ANALYSIS
# ==================================================

elif page == "AI Analysis":

    st.title("AI Coronary CT Analysis")

    st.info(
        "Upload a ZIP file containing DICOM CT slices. "
        "The experimental U-Net model will generate a "
        "segmentation volume."
    )

    if not MODEL_PATH.is_file():
        st.error(
            "Model file not found: models/best_model.pth. "
            "Please make sure the trained model is included "
            "in your application repository."
        )
        st.stop()

    patients = get_patients()

    if not patients:
        st.warning(
            "Please register a patient before starting an analysis."
        )
        st.stop()

    patient_options = {
        f"{p.patient_id} — {p.full_name}": p.patient_id
        for p in patients
    }

    with st.form("analysis_form"):

        selected_patient = st.selectbox(
            "Select Patient",
            list(patient_options.keys()),
        )

        uploaded_file = st.file_uploader(
            "Upload DICOM ZIP file",
            type=["zip"],
        )

        threshold = st.slider(
            "Segmentation Threshold",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
        )

        run_analysis = st.form_submit_button(
            "Start AI Analysis",
            use_container_width=True,
        )

    if run_analysis:

        if uploaded_file is None:
            st.error("Please upload a DICOM ZIP file.")

        else:

            selected_patient_id = patient_options[selected_patient]

            analysis_id = None

            progress = st.progress(0)
            status_message = st.empty()

            try:

                status_message.info("Preparing uploaded scan...")
                progress.progress(10)

                with tempfile.TemporaryDirectory() as temp_dir:

                    zip_path = Path(temp_dir) / "uploaded_scan.zip"

                    with open(zip_path, "wb") as file:
                        file.write(uploaded_file.getvalue())

                    extract_dir = Path(temp_dir) / "dicom"
                    extract_dir.mkdir()

                    status_message.info("Extracting DICOM files...")

                    safe_extract_zip(
                        zip_path,
                        extract_dir,
                    )

                    progress.progress(25)

                    dicom_folder, series_id = find_dicom_folder(
                        extract_dir
                    )

                    if dicom_folder is None:
                        raise ValueError(
                            "No valid DICOM series found in the ZIP file."
                        )

                    status_message.info(
                        "Reading original CT volume..."
                    )

                    series_files = (
                        sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
                            dicom_folder,
                            series_id,
                        )
                    )

                    reader = sitk.ImageSeriesReader()
                    reader.SetFileNames(list(series_files))

                    original_ct = reader.Execute()

                    with get_session() as session:

                        patient = session.scalar(
                            select(Patient).where(
                                Patient.patient_id
                                == selected_patient_id
                            )
                        )

                        if patient is None:
                            raise ValueError("Selected patient not found.")

                        analysis = AnalysisHistory(
                            patient_id=patient.id,
                            scan_filename=Path(
                                uploaded_file.name
                            ).name,
                            threshold=float(threshold),
                            status="Processing",
                        )

                        session.add(analysis)
                        session.commit()

                        analysis_id = analysis.id

                    progress.progress(40)

                    ct_path = RESULTS_DIR / f"ct_{analysis_id}.nii.gz"

                    sitk.WriteImage(
                        original_ct,
                        str(ct_path),
                    )

                    output_name = (
                        f"prediction_{selected_patient_id}_"
                        f"{uuid.uuid4().hex[:8]}.nii.gz"
                    )

                    output_path = RESULTS_DIR / output_name

                    status_message.info(
                        "Running CardioVision AI segmentation..."
                    )

                    predict_volume(
                        dicom_folder,
                        str(output_path),
                        float(threshold),
                    )

                    if not output_path.is_file():
                        raise RuntimeError(
                            "Prediction finished but output file "
                            "was not created."
                        )

                    with get_session() as session:

                        record = session.get(
                            AnalysisHistory,
                            analysis_id,
                        )

                        record.status = "Completed"
                        record.output_filename = output_name
                        record.error_message = None

                        session.commit()

                    progress.progress(100)

                    status_message.success(
                        "AI analysis completed successfully!"
                    )

                    st.success(
                        f"Analysis ID: {analysis_id}"
                    )

                    with open(output_path, "rb") as file:
                        st.download_button(
                            "Download Segmentation",
                            data=file.read(),
                            file_name=output_name,
                            mime="application/gzip",
                        )

                    st.info(
                        "The analysis record has been saved. "
                        "You can view it in Analysis History."
                    )

            except Exception as error:

                if analysis_id is not None:

                    try:
                        with get_session() as session:

                            record = session.get(
                                AnalysisHistory,
                                analysis_id,
                            )

                            if record:
                                record.status = "Failed"
                                record.error_message = str(error)
                                session.commit()

                    except Exception:
                        pass

                st.error(f"Analysis failed: {error}")


# ==================================================
# 4. ANALYSIS HISTORY
# ==================================================

elif page == "Analysis History":

    st.title("Analysis History")

    history = get_analyses()

    if not history:
        st.info("No analysis history available.")

    else:

        st.write(f"Total analyses: **{len(history)}**")

        for item in history:

            with st.expander(
                f"Analysis #{item['id']} — "
                f"{item['patient_name']} — {item['status']}"
            ):

                st.write(f"**Patient ID:** {item['patient_id']}")
                st.write(f"**Patient Name:** {item['patient_name']}")
                st.write(f"**Scan:** {item['scan_filename']}")
                st.write(f"**Threshold:** {item['threshold']}")
                st.write(f"**Status:** {item['status']}")
                st.write(f"**Created:** {item['created_at']}")

                if item["error_message"]:
                    st.error(item["error_message"])

                if (
                    item["status"] == "Completed"
                    and item["output_filename"]
                ):

                    output_path = (
                        RESULTS_DIR
                        / Path(item["output_filename"]).name
                    )

                    if output_path.is_file():

                        with open(output_path, "rb") as file:

                            st.download_button(
                                "Download Segmentation",
                                data=file.read(),
                                file_name=item["output_filename"],
                                mime="application/gzip",
                                key=f"download_{item['id']}",
                            )

                        st.subheader("Segmentation Viewer")

                        try:

                            ct_array, seg_array = load_viewer_arrays(
                                item["id"],
                                item["output_filename"],
                            )

                            plane = st.selectbox(
                                "Viewing Plane",
                                ["Axial", "Coronal", "Sagittal"],
                                key=f"plane_{item['id']}",
                            )

                            if plane == "Axial":
                                maximum = ct_array.shape[0] - 1
                            elif plane == "Coronal":
                                maximum = ct_array.shape[1] - 1
                            else:
                                maximum = ct_array.shape[2] - 1

                            slice_index = st.slider(
                                "Slice Index",
                                min_value=0,
                                max_value=maximum,
                                value=maximum // 2,
                                key=f"slice_{item['id']}_{plane}",
                            )

                            if plane == "Axial":
                                ct_slice = ct_array[slice_index, :, :]
                                mask_slice = seg_array[slice_index, :, :]

                            elif plane == "Coronal":
                                ct_slice = ct_array[:, slice_index, :]
                                mask_slice = seg_array[:, slice_index, :]

                            else:
                                ct_slice = ct_array[:, :, slice_index]
                                mask_slice = seg_array[:, :, slice_index]

                            preview = create_slice_image(
                                ct_slice,
                                mask_slice,
                            )

                            st.image(
                                preview,
                                caption=f"{plane} view — Slice {slice_index}",
                                use_container_width=True,
                            )

                            st.write(
                                "Foreground voxels:",
                                int(np.count_nonzero(seg_array)),
                            )

                        except Exception as error:
                            st.warning(
                                f"Viewer unavailable: {error}"
                            )

                    else:
                        st.warning(
                            "The output file is not available on this "
                            "server. The database record still exists."
                        )

                if st.button(
                    "Delete Analysis Record",
                    key=f"delete_analysis_{item['id']}",
                ):

                    try:

                        with get_session() as session:

                            record = session.get(
                                AnalysisHistory,
                                item["id"],
                            )

                            if record:
                                session.delete(record)
                                session.commit()

                        st.success("Analysis record deleted.")
                        st.rerun()

                    except Exception as error:
                        st.error(str(error))


# ==================================================
# 5. REPORTS
# ==================================================

elif page == "Reports":

    st.title("Analysis Reports")

    history = get_analyses()

    total = len(history)

    completed = sum(
        1 for item in history
        if item["status"] == "Completed"
    )

    failed = sum(
        1 for item in history
        if item["status"] == "Failed"
    )

    processing = sum(
        1 for item in history
        if item["status"] == "Processing"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total", total)
    col2.metric("Completed", completed)
    col3.metric("Failed", failed)
    col4.metric("Processing", processing)

    st.divider()

    st.subheader("Analysis Records")

    if history:

        for item in history:

            st.write(
                f"**#{item['id']} — {item['patient_name']}**"
            )

            st.write(
                f"Scan: {item['scan_filename']} | "
                f"Status: {item['status']} | "
                f"Threshold: {item['threshold']}"
            )

            st.divider()

        csv_buffer = io.StringIO()

        writer = csv.writer(csv_buffer)

        writer.writerow([
            "Analysis ID",
            "Patient ID",
            "Patient Name",
            "Scan Filename",
            "Output Filename",
            "Threshold",
            "Status",
            "Created At",
            "Error Message",
        ])

        for item in history:

            writer.writerow([
                item["id"],
                item["patient_id"],
                item["patient_name"],
                item["scan_filename"],
                item["output_filename"],
                item["threshold"],
                item["status"],
                item["created_at"],
                item["error_message"],
            ])

        st.download_button(
            "Download Reports as CSV",
            data=csv_buffer.getvalue(),
            file_name="cardiovision_analysis_report.csv",
            mime="text/csv",
        )

    else:
        st.info("No reports available yet.")


# ==================================================
# 6. ABOUT
# ==================================================

elif page == "About":

    st.title("About CardioVision AI")

    st.subheader("Project Overview")

    st.write(
        """
        CardioVision AI is an experimental web-based application
        developed to support the exploration of coronary artery
        segmentation from CT imaging data.

        It uses a deep learning model based on the U-Net
        architecture to generate segmentation predictions
        from uploaded CT scans.
        """
    )

    st.subheader("Project Modules")

    st.write("""
    1. Dashboard — Overview of patients and analyses.
    2. Patients — Patient registration and management.
    3. AI Analysis — DICOM upload and segmentation prediction.
    4. Analysis History — Previous analysis records and viewer.
    5. Reports — Analysis summaries and CSV export.
    6. About — Project information and disclaimer.
    """)

    st.subheader("Technology Stack")

    st.write("""
    - Python
    - Streamlit
    - PyTorch
    - U-Net
    - SimpleITK
    - NumPy
    - PostgreSQL (Neon)
    - SQLAlchemy
    """)

    st.subheader("Important Disclaimer")

    st.warning(
        """
        CardioVision AI is an experimental academic project.
        Its model has not been clinically validated.

        The generated segmentation results are for research
        and educational purposes only. They must not be used
        as a medical diagnosis or as a substitute for
        professional clinical evaluation.
        """
    )

    st.caption("CardioVision AI — Academic Project")
