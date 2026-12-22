import os
import streamlit as st
import uuid
import zipfile
import tempfile
import io
import numpy as np
import SimpleITK as sitk
from PIL import Image
from database import db, Patient, AnalysisHistory, init_db
from sqlalchemy.exc import IntegrityError
from flask import Flask, request, jsonify, send_file, render_template
from werkzeug.utils import secure_filename


from predict import predict_volume

# Load database credentials from Streamlit Secrets
DB_KEYS = ["DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD"]

for key in DB_KEYS:
    if key in st.secrets:
        os.environ[key] = str(st.secrets[key])

app = Flask(__name__)
# Initialize PostgreSQL database
init_db(app)

# Create database tables
with app.app_context():
    db.create_all()

app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({
        "backend": "running",
        "model_file": os.path.exists(
            os.path.join(BASE_DIR, "models", "best_model.pth")
        )
    })




@app.route("/api/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "Please upload a ZIP file containing DICOM slices"}), 400

    uploaded_file = request.files["file"]

    if not uploaded_file.filename.lower().endswith(".zip"):
        return jsonify({"error": "Only ZIP files are accepted"}), 400

    selected_patient_id = request.form.get("patient_id", "").strip()

    if not selected_patient_id:
        return jsonify({"error": "Please select a patient"}), 400

    patient = Patient.query.filter_by(
        patient_id=selected_patient_id
    ).first()

    if patient is None:
        return jsonify({"error": "Selected patient was not found"}), 404

    threshold = request.form.get("threshold", default=0.5, type=float)

    if not 0 < threshold < 1:
        return jsonify({"error": "Threshold must be between 0 and 1"}), 400

    analysis = None
    output_path = None

    try:
        with tempfile.TemporaryDirectory() as temp_dir:

            zip_path = os.path.join(
                temp_dir,
                secure_filename(uploaded_file.filename)
            )

            uploaded_file.save(zip_path)

            extract_dir = os.path.join(temp_dir, "dicom")
            os.makedirs(extract_dir)

            with zipfile.ZipFile(zip_path, "r") as archive:

                for member in archive.infolist():
                    destination = os.path.realpath(
                        os.path.join(extract_dir, member.filename)
                    )

                    if not destination.startswith(
                        os.path.realpath(extract_dir) + os.sep
                    ):
                        return jsonify({"error": "Invalid ZIP contents"}), 400

                archive.extractall(extract_dir)

            # Find DICOM series
            dicom_folder = None

            for root, dirs, files in os.walk(extract_dir):
                series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(root)

                if series_ids:
                    dicom_folder = root
                    break

            if dicom_folder is None:
                return jsonify({
                    "error": "No valid DICOM series found in ZIP"
                }), 400

            # Create analysis history record
            analysis = AnalysisHistory(
                patient_id=patient.id,
                scan_filename=secure_filename(uploaded_file.filename),
                threshold=threshold,
                status="Processing"
            )

            db.session.add(analysis)
            db.session.commit()

            # Generate prediction
            output_name = (
                f"prediction_{patient.patient_id}_"
                f"{uuid.uuid4().hex[:8]}.nii.gz"
            )

            output_path = os.path.join(RESULTS_DIR, output_name)
            
            
# Save original CT volume for the segmentation viewer
            series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(dicom_folder)
            if not series_ids:
                raise ValueError("No DICOM series found for saving original CT.")
            series_files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(dicom_folder,series_ids[0])
            ct_reader = sitk.ImageSeriesReader()
            ct_reader.SetFileNames(list(series_files))
            original_ct = ct_reader.Execute()
            ct_filename = f"ct_{analysis.id}.nii.gz"
            ct_path = os.path.join(RESULTS_DIR, ct_filename)
            sitk.WriteImage(original_ct, ct_path)
            print("Original CT saved:", ct_path)


            predict_volume(
                dicom_folder,
                output_path,
                threshold
            )

            # Update analysis record
            analysis.status = "Completed"
            analysis.output_filename = output_name
            analysis.error_message = None

            db.session.commit()

            app.logger.info(
                "Analysis %s completed for patient %s",
                analysis.id,
                patient.patient_id
            )

            response = send_file(
                output_path,
                as_attachment=True,
                download_name=output_name,
                mimetype="application/gzip"
)
            response.headers["X-Analysis-ID"] = str(analysis.id)
            response.headers["X-Output-Filename"] = output_name
            return response

    except Exception as error:
        db.session.rollback()

        app.logger.exception("Prediction failed")

        # Mark the existing analysis record as failed
        if analysis is not None:
            try:
                failed_analysis = db.session.get(
                    AnalysisHistory,
                    analysis.id
                )

                if failed_analysis:
                    failed_analysis.status = "Failed"
                    failed_analysis.error_message = str(error)
                    db.session.commit()

            except Exception:
                db.session.rollback()
                app.logger.exception(
                    "Could not update failed analysis record"
                )

        return jsonify({"error": str(error)}), 500



# ==========================================
# CARDIOVISION AI - FRONTEND PAGE ROUTES
# ==========================================

@app.route("/patients")
def patients():
    return render_template("patients.html")

@app.route("/history")
def history():
    return render_template("history.html")


@app.route("/analysis")
def analysis():
    return render_template("analysis.html")


@app.route("/viewer")
def viewer_page():
    return render_template("viewer.html")



@app.route("/reports")
def reports():
    return render_template("reports.html")


@app.route("/about")
def about():
    return render_template("about.html")


# ==========================================
# PATIENT DATABASE API
# ==========================================

@app.route("/api/patients", methods=["GET"])
def get_patients():
    patients = Patient.query.order_by(
        Patient.created_at.desc()
    ).all()

    result = []

    for patient in patients:
        result.append({
            "id": patient.id,
            "patient_id": patient.patient_id,
            "full_name": patient.full_name,
            "age": patient.age,
            "gender": patient.gender,
            "phone": patient.phone,
            "doctor_name": patient.doctor_name,
            "clinical_notes": patient.clinical_notes,
            "created_at": (
                patient.created_at.isoformat()
                if patient.created_at else None
            )
        })

    return jsonify({
        "success": True,
        "patients": result
    })


@app.route("/api/patients", methods=["POST"])
def add_patient():
    data = request.get_json(silent=True) or {}

    patient_id = str(data.get("patient_id", "")).strip()
    full_name = str(data.get("full_name", "")).strip()
    gender = str(data.get("gender", "")).strip()

    if not patient_id or not full_name or not gender:
        return jsonify({
            "success": False,
            "message": "Patient ID, name and gender are required."
        }), 400

    try:
        age = int(data.get("age"))

        if age < 1 or age > 120:
            raise ValueError

    except (TypeError, ValueError):
        return jsonify({
            "success": False,
            "message": "Please enter a valid age between 1 and 120."
        }), 400

    patient = Patient(
        patient_id=patient_id,
        full_name=full_name,
        age=age,
        gender=gender,
        phone=data.get("phone"),
        doctor_name=data.get("doctor_name"),
        clinical_notes=data.get("clinical_notes")
    )

    try:
        db.session.add(patient)
        db.session.commit()

        return jsonify({
            "success": True,
            "message": "Patient added successfully.",
            "patient_id": patient.patient_id
        }), 201

    except IntegrityError:
        db.session.rollback()

        return jsonify({
            "success": False,
            "message": "This Patient ID already exists."
        }), 409

    except Exception:
        db.session.rollback()

        app.logger.exception("Error saving patient")

        return jsonify({
            "success": False,
            "message": "Unable to save patient."
        }), 500
@app.route("/api/patients/<int:patient_id>", methods=["DELETE"])
def delete_patient(patient_id):
    patient = db.session.get(Patient, patient_id)

    if patient is None:
        return jsonify({
            "success": False,
            "message": "Patient not found."
        }), 404

    try:
        db.session.delete(patient)
        db.session.commit()

        return jsonify({
            "success": True,
            "message": "Patient deleted successfully."
        })

    except Exception as e:
        db.session.rollback()
        return jsonify({
            "success": False,
            "message": "Unable to delete patient."
        }), 500

@app.route("/api/patients/<int:patient_id>", methods=["PUT"])
def update_patient(patient_id):
    patient = db.session.get(Patient, patient_id)

    if patient is None:
        return jsonify({
            "success": False,
            "message": "Patient not found."
        }), 404

    data = request.get_json(silent=True) or {}

    full_name = str(data.get("full_name", "")).strip()
    gender = str(data.get("gender", "")).strip()

    if not full_name or not gender:
        return jsonify({
            "success": False,
            "message": "Name and gender are required."
        }), 400

    try:
        age = int(data.get("age"))

        if age < 1 or age > 120:
            raise ValueError

    except (TypeError, ValueError):
        return jsonify({
            "success": False,
            "message": "Enter a valid age between 1 and 120."
        }), 400

    try:
        patient.full_name = full_name
        patient.age = age
        patient.gender = gender
        patient.phone = data.get("phone")
        patient.doctor_name = data.get("doctor_name")
        patient.clinical_notes = data.get("clinical_notes")

        db.session.commit()

        return jsonify({
            "success": True,
            "message": "Patient updated successfully."
        })

    except Exception:
        db.session.rollback()
        app.logger.exception("Patient update failed")

        return jsonify({
            "success": False,
            "message": "Unable to update patient."
        }), 500


# Get CT Analysis History
@app.route("/api/analysis-history", methods=["GET"])
def get_analysis_history():
    try:
        analyses = AnalysisHistory.query.order_by(
            AnalysisHistory.created_at.desc()
        ).all()

        history = []

        for analysis in analyses:
            history.append({
                "id": analysis.id,
                "patient_id": analysis.patient.patient_id,
                "patient_name": analysis.patient.full_name,
                "scan_filename": analysis.scan_filename,
                "output_filename": analysis.output_filename,
                "threshold": analysis.threshold,
                "status": analysis.status,
                "error_message": analysis.error_message,
                "created_at": (
                    analysis.created_at.strftime("%d-%m-%Y %I:%M %p")
                    if analysis.created_at else ""
                )
            })

        return jsonify({
            "success": True,
            "total": len(history),
            "history": history
        })

    except Exception as error:
        app.logger.exception("Could not retrieve analysis history")

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500




@app.route(
    "/api/analysis-history/<int:analysis_id>/view/<path:filename>",
    methods=["GET"]
)
def view_analysis(analysis_id, filename):
    try:
        analysis = db.session.get(AnalysisHistory, analysis_id)

        if analysis is None:
            return jsonify({"error": "Analysis record not found"}), 404

        if analysis.status != "Completed" or not analysis.output_filename:
            return jsonify({"error": "Segmentation is not available"}), 404

        # Use the filename saved in the database
        saved_filename = os.path.basename(analysis.output_filename)

        # Prevent access to unrelated files
        requested_filename = os.path.basename(filename)

        if requested_filename != saved_filename:
            return jsonify({"error": "Filename mismatch"}), 403

        output_path = os.path.join(RESULTS_DIR, saved_filename)

        if not os.path.isfile(output_path):
            return jsonify({"error": "Segmentation file not found"}), 404

        return send_file(
            output_path,
            mimetype="application/gzip",
            as_attachment=False,
            download_name=saved_filename
        )

    except Exception as error:
        app.logger.exception("Viewer route failed")
        return jsonify({"error": str(error)}), 500




@app.route("/api/analysis-history/<int:analysis_id>/slice-info")
def segmentation_slice_info(analysis_id):
    try:
        analysis = db.session.get(AnalysisHistory, analysis_id)

        if analysis is None or analysis.status != "Completed":
            return jsonify({"error": "Completed analysis not found"}), 404

        filename = os.path.basename(analysis.output_filename or "")
        output_path = os.path.join(RESULTS_DIR, filename)

        if not os.path.isfile(output_path):
            return jsonify({"error": "Segmentation file not found"}), 404

        image = sitk.ReadImage(output_path)
        array = sitk.GetArrayFromImage(image)

        z, y, x = array.shape

        return jsonify({
            "analysis_id": analysis_id,
            "shape": {"axial": z, "coronal": y, "sagittal": x},
            "foreground_voxels": int(np.count_nonzero(array))
        })

    except Exception as error:
        app.logger.exception("Slice information error")
        return jsonify({"error": str(error)}), 500



@app.route("/api/analysis-history/<int:analysis_id>/slice/<plane>/<int:index>")
def segmentation_slice(analysis_id, plane, index):
    try:
        analysis = db.session.get(AnalysisHistory, analysis_id)

        if analysis is None or analysis.status != "Completed":
            return jsonify({"error": "Completed analysis not found"}), 404

        # Load segmentation
        filename = os.path.basename(analysis.output_filename or "")
        output_path = os.path.join(RESULTS_DIR, filename)

        # Load original CT
        ct_filename = f"ct_{analysis_id}.nii.gz"
        ct_path = os.path.join(RESULTS_DIR, ct_filename)

        if not os.path.isfile(output_path):
            return jsonify({"error": "Segmentation file not found"}), 404

        if not os.path.isfile(ct_path):
            return jsonify({"error": "Original CT file not found. Please run a new analysis."}), 404

        seg_image = sitk.ReadImage(output_path)
        ct_image = sitk.ReadImage(ct_path)

        seg_array = sitk.GetArrayFromImage(seg_image)
        ct_array = sitk.GetArrayFromImage(ct_image)

        if seg_array.shape != ct_array.shape:
            return jsonify({"error": "CT and segmentation dimensions do not match"}), 500

        # Select viewing plane
        if plane == "axial":
            if not 0 <= index < ct_array.shape[0]:
                return jsonify({"error": "Invalid slice index"}), 400
            ct_slice = ct_array[index, :, :]
            mask_slice = seg_array[index, :, :]

        elif plane == "coronal":
            if not 0 <= index < ct_array.shape[1]:
                return jsonify({"error": "Invalid slice index"}), 400
            ct_slice = ct_array[:, index, :]
            mask_slice = seg_array[:, index, :]

        elif plane == "sagittal":
            if not 0 <= index < ct_array.shape[2]:
                return jsonify({"error": "Invalid slice index"}), 400
            ct_slice = ct_array[:, :, index]
            mask_slice = seg_array[:, :, index]

        else:
            return jsonify({"error": "Invalid viewing plane"}), 400

        # Convert CT to grayscale
        ct_window = np.clip(ct_slice.astype(np.float32), -200, 800)
        grayscale = ((ct_window + 200) / 1000 * 255).astype(np.uint8)

        rgb_image = np.stack([grayscale] * 3, axis=-1)

        # Highlight predicted regions in red
        mask = mask_slice > 0
        rgb_image[mask] = (
            0.5 * rgb_image[mask] +
            0.5 * np.array([255, 0, 0])
        ).astype(np.uint8)

        png_image = Image.fromarray(rgb_image)

        buffer = io.BytesIO()
        png_image.save(buffer, format="PNG")
        buffer.seek(0)

        return send_file(buffer, mimetype="image/png")

    except Exception as error:
        app.logger.exception("Segmentation slice error")
        return jsonify({"error": str(error)}), 500

 

    
   

       



@app.route("/api/analysis-history/<int:analysis_id>/download", methods=["GET"])
def download_analysis(analysis_id):
    try:
        analysis = db.session.get(AnalysisHistory, analysis_id)

        if analysis is None:
            return jsonify({
                "success": False,
                "error": "Analysis record not found."
            }), 404

        if analysis.status != "Completed" or not analysis.output_filename:
            return jsonify({
                "success": False,
                "error": "No completed output is available."
            }), 404

        filename = os.path.basename(analysis.output_filename)
        output_path = os.path.join(RESULTS_DIR, filename)

        if not os.path.isfile(output_path):
            return jsonify({
                "success": False,
                "error": "Output file not found on the server."
            }), 404

        return send_file(
            output_path,
            as_attachment=True,
            download_name=filename,
            mimetype="application/gzip"
        )

    except Exception as error:
        app.logger.exception("Could not download analysis output")
        return jsonify({
            "success": False,
            "error": str(error)
        }), 500

@app.route("/api/analysis-history/<int:analysis_id>", methods=["DELETE"])
def delete_analysis(analysis_id):
    try:
        analysis = db.session.get(AnalysisHistory, analysis_id)

        if analysis is None:
            return jsonify({
                "success": False,
                "error": "Analysis record not found."
            }), 404

        # Remove the associated output file, if available
        if analysis.output_filename:
            filename = os.path.basename(analysis.output_filename)
            output_path = os.path.join(RESULTS_DIR, filename)

            if os.path.isfile(output_path):
                os.remove(output_path)

        db.session.delete(analysis)
        db.session.commit()

        return jsonify({
            "success": True,
            "message": "Analysis record deleted successfully."
        })

    except Exception as error:
        db.session.rollback()
        app.logger.exception("Could not delete analysis record")

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500


# if __name__ == "__main__":
#     app.run(host="127.0.0.1", port=5000, debug=True)


