
import os
from datetime import datetime
from functools import lru_cache

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Text,
    Float,
    DateTime,
    ForeignKey,
)
from sqlalchemy.engine import URL
from sqlalchemy.orm import declarative_base, relationship, sessionmaker


Base = declarative_base()


# -----------------------------
# Database connection
# -----------------------------

@lru_cache(maxsize=1)
def get_engine():
    db_host = os.getenv("DB_HOST")
    db_port = os.getenv("DB_PORT")
    db_name = os.getenv("DB_NAME")
    db_user = os.getenv("DB_USER")
    db_password = os.getenv("DB_PASSWORD")

    required_settings = {
        "DB_HOST": db_host,
        "DB_PORT": db_port,
        "DB_NAME": db_name,
        "DB_USER": db_user,
        "DB_PASSWORD": db_password,
    }

    missing = [
        key for key, value in required_settings.items()
        if not value
    ]

    if missing:
        raise RuntimeError(
            "Missing database settings: " + ", ".join(missing)
        )

    database_url = URL.create(
        drivername="postgresql+psycopg2",
        username=db_user,
        password=db_password,
        host=db_host,
        port=int(db_port),
        database=db_name,
    )

    return create_engine(
        database_url,
        connect_args={"sslmode": "require"},
        pool_pre_ping=True,
        pool_recycle=300,
    )


@lru_cache(maxsize=1)
def get_session_factory():
    return sessionmaker(
        bind=get_engine(),
        autoflush=False,
        autocommit=False,
    )


def get_session():
    return get_session_factory()()


def init_db():
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    return engine


# -----------------------------
# Patient table
# -----------------------------

class Patient(Base):
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True)

    patient_id = Column(String, unique=True, nullable=False)
    full_name = Column(String, nullable=False)
    age = Column(Integer)
    gender = Column(String)
    phone = Column(String)
    doctor_name = Column(String)
    clinical_notes = Column(Text)

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )

    analyses = relationship(
        "AnalysisHistory",
        back_populates="patient"
    )


# -----------------------------
# Analysis history table
# -----------------------------

class AnalysisHistory(Base):
    __tablename__ = "analysis_history"

    id = Column(Integer, primary_key=True)

    patient_id = Column(
        Integer,
        ForeignKey("patients.id")
    )

    scan_filename = Column(String)
    output_filename = Column(String)
    threshold = Column(Float)

    status = Column(String)
    error_message = Column(Text)

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )

    patient = relationship(
        "Patient",
        back_populates="analyses"
    )
