
import os
from datetime import datetime

from dotenv import load_dotenv
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import URL

# Load database settings from .env
load_dotenv()

# Create SQLAlchemy object
db = SQLAlchemy()



def init_db(app):
    """Connect Flask to Neon PostgreSQL securely."""

    required_settings = [
        "DB_HOST",
        "DB_PORT",
        "DB_NAME",
        "DB_USER",
        "DB_PASSWORD"
    ]

    missing = [
        key for key in required_settings
        if not os.getenv(key)
    ]

    if missing:
        raise RuntimeError(
            f"Missing database settings in .env: {', '.join(missing)}"
        )

    database_url = URL.create(
        drivername="postgresql+psycopg2",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT")),
        database=os.getenv("DB_NAME"),
        query={"sslmode": "require"}
    )

    app.config["SQLALCHEMY_DATABASE_URI"] = database_url
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    
    app.config["SQLALCHEMY_ENGINE_OPTIONS"] = {
    "pool_pre_ping": True,
    "pool_recycle": 300,
    "pool_timeout": 30,
    "pool_size": 5,
    "max_overflow": 2
}

    db.init_app(app)

    

   


# Patient database table
class Patient(db.Model):
    __tablename__ = "patients"

    id = db.Column(db.Integer, primary_key=True)

    patient_id = db.Column(
        db.String(30), unique=True, nullable=False
    )

    full_name = db.Column(
        db.String(120), nullable=False
    )

    age = db.Column(db.Integer, nullable=False)

    gender = db.Column(
        db.String(20), nullable=False
    )

    phone = db.Column(db.String(20))

    doctor_name = db.Column(db.String(120))

    clinical_notes = db.Column(db.Text)

    created_at = db.Column(
        db.DateTime, default=datetime.utcnow
    )

    # Relationship with analysis history
    analyses = db.relationship(
        "AnalysisHistory",
        backref="patient",
        lazy=True,
        cascade="all, delete-orphan"
    )


# CT Analysis History table
class AnalysisHistory(db.Model):
    __tablename__ = "analysis_history"

    id = db.Column(db.Integer, primary_key=True)

    patient_id = db.Column(
        db.Integer,
        db.ForeignKey("patients.id"),
        nullable=False
    )

    scan_filename = db.Column(
        db.String(255),
        nullable=False
    )

    output_filename = db.Column(
        db.String(255)
    )

    threshold = db.Column(
        db.Float,
        default=0.5
    )

    status = db.Column(
        db.String(30),
        default="Processing"
    )

    error_message = db.Column(db.Text)

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )
