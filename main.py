from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse, Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi import Request
from fastapi.exceptions import RequestValidationError

from sqlalchemy import (
    create_engine, Column, Integer, String,
    ForeignKey, text, Boolean
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session, relationship

from pydantic import BaseModel, EmailStr
from typing import Optional
from passlib.context import CryptContext

import jwt
import datetime as dt
import os
import io
import json
import random
import string
import threading
import requests

# ─────────────────────────────────────────────
# 1. CONFIG
# ─────────────────────────────────────────────
SECRET_KEY        = os.getenv("SECRET_KEY", "change-me-in-production")
ALGORITHM         = "HS256"
otp_store: dict   = {}

HF_API_URL  = "https://api-inference.huggingface.co/models/openai/whisper-base"
HF_TOKEN    = os.getenv("HUGGINGFACE_TOKEN")
HF_HEADERS  = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./vocalink.db")
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine       = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base         = declarative_base()
pwd_context  = CryptContext(schemes=["bcrypt"], deprecated="auto")

CORS_HEADERS = {
    "Access-Control-Allow-Origin":  "*",
    "Access-Control-Allow-Methods": "GET, POST, PUT, PATCH, DELETE, OPTIONS",
    "Access-Control-Allow-Headers": "*",
}

app = FastAPI(title="VocaLink API")

# ── CORS middleware ────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Force CORS on ALL responses including errors ──────────────────────────────
@app.middleware("http")
async def force_cors(request: Request, call_next):
    if request.method == "OPTIONS":
        return Response(status_code=200, headers={**CORS_HEADERS, "Access-Control-Max-Age": "86400"})
    try:
        response = await call_next(request)
    except Exception as exc:
        response = JSONResponse(status_code=500, content={"detail": str(exc)})
    for k, v in CORS_HEADERS.items():
        response.headers[k] = v
    return response

# ── Exception handlers also include CORS headers ─────────────────────────────
@app.exception_handler(HTTPException)
async def http_exc_handler(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail}, headers=CORS_HEADERS)

@app.exception_handler(RequestValidationError)
async def validation_exc_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": exc.errors()}, headers=CORS_HEADERS)

@app.exception_handler(Exception)
async def generic_exc_handler(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": str(exc)}, headers=CORS_HEADERS)


# ─────────────────────────────────────────────
# 2. MODELS
# ─────────────────────────────────────────────

class OTPToken(Base):
    __tablename__ = "otp_tokens"
    id         = Column(Integer, primary_key=True, index=True)
    email      = Column(String, index=True)
    code       = Column(String)
    expires_at = Column(String)
    used       = Column(Boolean, default=False)


class User(Base):
    __tablename__ = "users"
    id              = Column(Integer, primary_key=True, index=True)
    username        = Column(String, unique=True, index=True)
    email           = Column(String, unique=True, index=True)
    hashed_password = Column(String)
    status          = Column(String, default="STUDENT")  # STUDENT | TEACHER
    is_verified     = Column(Integer, default=0)  # 0=unverified, 1=verified (DB uses INTEGER)

    teacher_profile = relationship("TeacherProfile", back_populates="user", uselist=False)
    student_profile = relationship("StudentProfile",  back_populates="user", uselist=False)


class TeacherProfile(Base):
    __tablename__  = "teacher_profiles"
    id             = Column(Integer, primary_key=True, index=True)
    user_id        = Column(Integer, ForeignKey("users.id"))
    first_name     = Column(String, default="")
    last_name      = Column(String, default="")
    display_name   = Column(String, default="")
    contact_number = Column(String, default="")
    room_section   = Column(String, default="")
    department     = Column(String, default="")
    grade_handled  = Column(String, default="")
    organization   = Column(String, default="")
    bio            = Column(String, default="")

    user     = relationship("User",           back_populates="teacher_profile")
    students = relationship("StudentProfile", back_populates="instructor")
    sessions = relationship("ClassSession",   back_populates="teacher")


class StudentProfile(Base):
    __tablename__   = "student_profiles"
    id              = Column(Integer, primary_key=True, index=True)
    user_id         = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    instructor_id   = Column(Integer, ForeignKey("teacher_profiles.id", ondelete="SET NULL"), nullable=True)
    first_name      = Column(String, nullable=True)
    last_name       = Column(String, nullable=True)
    bio             = Column(String, nullable=True)
    grade_level     = Column(String, nullable=True)
    disability_type = Column(String, nullable=True)
    last_seen = Column(String, nullable=True)

    instructor = relationship("TeacherProfile", back_populates="students")
    user       = relationship("User",           back_populates="student_profile")


# ── DB-backed session — one row per session, multiple per teacher ────────────
class ClassSession(Base):
    __tablename__ = "class_sessions"
    id           = Column(Integer, primary_key=True, index=True)
    teacher_id   = Column(Integer, ForeignKey("teacher_profiles.id", ondelete="CASCADE"))
    session_code = Column(String)
    is_active    = Column(Boolean, default=True)
    started_at   = Column(String, default=lambda: dt.datetime.utcnow().isoformat())
    ended_reason = Column(String, nullable=True)  # "manual" | "inactivity" | None
    ended_at     = Column(String, nullable=True)

    teacher = relationship("TeacherProfile", back_populates="sessions")


# ── Caption messages — saved to DB, polled every 1-2 s by students ──────────
class CCMessage(Base):
    __tablename__ = "cc_messages"
    id         = Column(Integer, primary_key=True, index=True)
    teacher_id = Column(Integer, ForeignKey("teacher_profiles.id", ondelete="CASCADE"), nullable=True)
    session_id = Column(Integer, ForeignKey("class_sessions.id", ondelete="SET NULL"), nullable=True)
    text       = Column(String)
    speaker    = Column(String, default="teacher")
    sent_at    = Column(String, default=lambda: dt.datetime.utcnow().isoformat())


class AACLog(Base):
    __tablename__ = "aac_logs"
    id           = Column(Integer, primary_key=True, index=True)
    user_id      = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"))
    session_id   = Column(Integer, ForeignKey("class_sessions.id", ondelete="SET NULL"), nullable=True)
    student_name = Column(String, nullable=True)     # captured name at log time — survives account deletion
    icon_id      = Column(String)
    icon_label   = Column(String)
    message      = Column(String, nullable=True)
    icon_sequence = Column(String, nullable=True)    # JSON list of icon_ids in a sent message (LSTM training data)
    tapped_at    = Column(String, default=lambda: dt.datetime.utcnow().isoformat())

class CommunicationRequest(Base):
    __tablename__ = "communication_requests"
    id           = Column(Integer, primary_key=True, index=True)
    student_id   = Column(Integer, ForeignKey("student_profiles.id", ondelete="CASCADE"))
    session_id   = Column(Integer, ForeignKey("class_sessions.id", ondelete="SET NULL"), nullable=True)
    request_type = Column(String)   # "medication" | "bathroom" | "assistance"
    status       = Column(String, default="pending")  # pending | acknowledged | resolved
    note         = Column(String, nullable=True)
    created_at   = Column(String, default=lambda: dt.datetime.utcnow().isoformat())
    resolved_at  = Column(String, nullable=True)

    student = relationship("StudentProfile")


class SessionParticipant(Base):
    __tablename__ = "session_participants"
    id         = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey("class_sessions.id", ondelete="CASCADE"))
    user_id    = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"))
    joined_at  = Column(String, default=lambda: dt.datetime.utcnow().isoformat())
    left_at    = Column(String, nullable=True)

class IconLibrary(Base):
    __tablename__ = "icon_library"
    id       = Column(String, primary_key=True)   # e.g. "water", "happy"
    label    = Column(String, nullable=False)
    emoji    = Column(String, nullable=False)
    category = Column(String, nullable=False)
    bg       = Column(String, nullable=False)      # hex background colour

Base.metadata.create_all(bind=engine)

# ── Seed icon_library once on startup ────────────────────────────────────────
_ICON_SEED = [
    ("water",         "Water",          "💧",  "needs",         "#E6F1FB"),
    ("food",          "Food",           "🍎",  "needs",         "#FAEEDA"),
    ("toilet",        "Bathroom",       "🚻",  "needs",         "#E1F5EE"),
    ("rest",          "Rest",           "😴",  "needs",         "#EEEDFE"),
    ("medicine",      "Medicine",       "💊",  "needs",         "#FCEBEB"),
    ("bag",           "My bag",         "🎒",  "needs",         "#F1EFE8"),
    ("happy",         "Happy",          "😊",  "emotions",      "#FAEEDA"),
    ("sad",           "Sad",            "😢",  "emotions",      "#E6F1FB"),
    ("sick",          "Sick",           "🤒",  "emotions",      "#FCEBEB"),
    ("scared",        "Scared",         "😨",  "emotions",      "#EEEDFE"),
    ("angry",         "Angry",          "😠",  "emotions",      "#FCEBEB"),
    ("confused",      "Confused",       "😕",  "emotions",      "#E1F5EE"),
    ("help",          "Help me",        "✋",  "classroom",     "#FAEEDA"),
    ("question",      "Question",       "❓",  "classroom",     "#E6F1FB"),
    ("done",          "I'm done",       "📖",  "classroom",     "#E1F5EE"),
    ("repeat",        "Repeat",         "🔁",  "classroom",     "#EEEDFE"),
    ("teacher",       "Teacher",        "👩‍🏫","classroom",     "#F1EFE8"),
    ("understand",    "Understand",     "💡",  "classroom",     "#FAEEDA"),
    ("yes",           "Yes",            "✅",  "actions",       "#E1F5EE"),
    ("no",            "No",             "❌",  "actions",       "#FCEBEB"),
    ("please",        "Please",         "🙏",  "actions",       "#EEEDFE"),
    ("thankyou",      "Thank you",      "🙏",  "actions",       "#E1F5EE"),
    ("wait",          "Wait",           "⏳",  "actions",       "#FAEEDA"),
    ("stop",          "Stop",           "🛑",  "actions",       "#FCEBEB"),
    ("emergency",     "Emergency",      "🚨",  "emergency",     "#FEE2E2"),
    ("hurt",          "I'm hurt",       "🤕",  "emergency",     "#FEE2E2"),
    ("stomachache",   "Tummy hurts",    "🤢",  "emergency",     "#FEE2E2"),
    ("dizzy",         "Dizzy",          "😵",  "emergency",     "#FEE2E2"),
    ("unsafe",        "Not safe",       "⚠️",  "emergency",     "#FEF3C7"),
    ("get_adult",     "Get adult",      "🙋",  "emergency",     "#FEF3C7"),
    ("math_plus",     "Plus",           "➕",  "math",          "#DBEAFE"),
    ("math_minus",    "Minus",          "➖",  "math",          "#DBEAFE"),
    ("math_times",    "Times",          "✖️",  "math",          "#DBEAFE"),
    ("math_divide",   "Divide",         "➗",  "math",          "#DBEAFE"),
    ("math_equals",   "Equals",         "🟰",  "math",          "#DBEAFE"),
    ("math_numbers",  "Numbers",        "🔢",  "math",          "#E0E7FF"),
    ("math_count",    "Count",          "🧮",  "math",          "#E0E7FF"),
    ("math_shapes",   "Shapes",         "📐",  "math",          "#E0E7FF"),
    ("math_measure",  "Measure",        "📏",  "math",          "#E0E7FF"),
    ("math_more",     "More",           "⬆️",  "math",          "#DCFCE7"),
    ("math_less",     "Less",           "⬇️",  "math",          "#DCFCE7"),
    ("math_answer",   "My answer",      "📝",  "math",          "#FEF9C3"),
    ("num_0",         "0",              "0️⃣",  "math",          "#E0E7FF"),
    ("num_1",         "1",              "1️⃣",  "math",          "#E0E7FF"),
    ("num_2",         "2",              "2️⃣",  "math",          "#E0E7FF"),
    ("num_3",         "3",              "3️⃣",  "math",          "#E0E7FF"),
    ("num_4",         "4",              "4️⃣",  "math",          "#E0E7FF"),
    ("num_5",         "5",              "5️⃣",  "math",          "#E0E7FF"),
    ("num_6",         "6",              "6️⃣",  "math",          "#E0E7FF"),
    ("num_7",         "7",              "7️⃣",  "math",          "#E0E7FF"),
    ("num_8",         "8",              "8️⃣",  "math",          "#E0E7FF"),
    ("num_9",         "9",              "9️⃣",  "math",          "#E0E7FF"),
    ("num_10",        "10",             "🔟",  "math",          "#E0E7FF"),
    ("comm_hello",    "Hello",          "👋",  "communication", "#FCE7F3"),
    ("comm_sorry",    "Sorry",          "😔",  "communication", "#FCE7F3"),
    ("comm_excuse",   "Excuse me",      "🙇",  "communication", "#FCE7F3"),
    ("comm_goodjob",  "Good job",       "👏",  "communication", "#FCE7F3"),
    ("comm_myturn",   "My turn",        "👉",  "communication", "#EDE9FE"),
    ("comm_yourturn", "Your turn",      "👈",  "communication", "#EDE9FE"),
    ("comm_talk",     "Talk to me",     "💬",  "communication", "#EDE9FE"),
    ("comm_listen",   "Listen",         "👂",  "communication", "#EDE9FE"),
    ("comm_louder",   "Louder",         "🔊",  "communication", "#E0F2FE"),
    ("comm_slower",   "Slow down",      "🐢",  "communication", "#E0F2FE"),
    ("cold",          "I'm cold",       "🥶",  "needs",         "#E6F1FB"),
    ("hot",           "Too hot",        "🥵",  "needs",         "#FCEBEB"),
    ("too_loud",      "Too loud",       "🔇",  "needs",         "#EEEDFE"),
    ("pencil",        "Need pencil",    "✏️",  "needs",         "#FAEEDA"),
    ("tissue",        "Tissue",         "🤧",  "needs",         "#E1F5EE"),
    ("need_break",    "Need a break",   "⏸️",  "needs",         "#F1EFE8"),
    ("go_outside",    "Go outside",     "🌳",  "needs",         "#E1F5EE"),
    ("fix_chair",     "Fix my seat",    "🪑",  "needs",         "#F1EFE8"),
    ("excited",       "Excited",        "🤩",  "emotions",      "#FAEEDA"),
    ("tired",         "Tired",          "😴",  "emotions",      "#E6F1FB"),
    ("bored",         "Bored",          "😑",  "emotions",      "#EEEDFE"),
    ("worried",       "Worried",        "😟",  "emotions",      "#FCEBEB"),
    ("frustrated",    "Frustrated",     "😤",  "emotions",      "#FCEBEB"),
    ("calm",          "Calm",           "😌",  "emotions",      "#E1F5EE"),
    ("proud",         "Proud",          "🏆",  "emotions",      "#FAEEDA"),
    ("embarrassed",   "Embarrassed",    "😳",  "emotions",      "#EEEDFE"),
    ("not_understand","Don't get it",   "🤔",  "classroom",     "#E6F1FB"),
    ("more_time",     "More time",      "⏰",  "classroom",     "#FAEEDA"),
    ("write",         "Write",          "✍️",  "classroom",     "#E1F5EE"),
    ("read",          "Read",           "📚",  "classroom",     "#F1EFE8"),
    ("group_work",    "Group work",     "👥",  "classroom",     "#EEEDFE"),
    ("worksheet",     "Worksheet",      "📄",  "classroom",     "#FAEEDA"),
    ("computer",      "Computer",       "💻",  "classroom",     "#E6F1FB"),
    ("show_me",       "Show me",        "👁️",  "classroom",     "#FAEEDA"),
    ("notebook",      "Notebook",       "📓",  "classroom",     "#E1F5EE"),
    ("sit_down",      "Sit down",       "🪑",  "classroom",     "#F1EFE8"),
    ("line_up",       "Line up",        "🚶",  "classroom",     "#E1F5EE"),
    ("activity",      "Activity",       "🎯",  "classroom",     "#EEEDFE"),
    ("more_a",        "More",           "🔼",  "actions",       "#E1F5EE"),
    ("give_me",       "Give me",        "🤲",  "actions",       "#FAEEDA"),
    ("come_here",     "Come here",      "🫵",  "actions",       "#EEEDFE"),
    ("open_it",       "Open",           "🔓",  "actions",       "#E1F5EE"),
    ("finished",      "Finished",       "🏁",  "actions",       "#E1F5EE"),
    ("go_a",          "Go",             "🚶",  "actions",       "#FAEEDA"),
    ("try_it",        "Try",            "💪",  "actions",       "#EEEDFE"),
    ("again",         "Again",          "🔄",  "actions",       "#E6F1FB"),
    ("headache",      "Headache",       "🤯",  "emergency",     "#FEE2E2"),
    ("cant_breathe",  "Can't breathe",  "😮‍💨","emergency",     "#FEE2E2"),
    ("bleeding",      "Bleeding",       "🩸",  "emergency",     "#FEE2E2"),
    ("very_scared",   "Very scared",    "😱",  "emergency",     "#FEE2E2"),
    ("being_bullied", "Being bullied",  "😢",  "emergency",     "#FEF3C7"),
    ("fell_down",     "I fell",         "🤸",  "emergency",     "#FEE2E2"),
    ("fever",         "Fever",          "🌡️",  "emergency",     "#FEE2E2"),
    ("math_time",     "Time",           "🕐",  "math",          "#DBEAFE"),
    ("math_money",    "Money",          "💵",  "math",          "#DBEAFE"),
    ("math_pattern",  "Pattern",        "🔷",  "math",          "#E0E7FF"),
    ("math_bigger",   "Bigger",         "🔼",  "math",          "#DCFCE7"),
    ("math_smaller",  "Smaller",        "🔽",  "math",          "#DCFCE7"),
    ("math_hundred",  "Hundred",        "💯",  "math",          "#E0E7FF"),
    ("comm_goodbye",      "Goodbye",      "🤚", "communication", "#FCE7F3"),
    ("comm_good_morning", "Good morning", "☀️", "communication", "#FCE7F3"),
    ("comm_i_want",       "I want",       "🙋", "communication", "#EDE9FE"),
    ("comm_i_like",       "I like",       "❤️", "communication", "#FCE7F3"),
    ("comm_i_dont_like",  "I don't like", "💔", "communication", "#FCE7F3"),
    ("comm_friend",       "Friend",       "🤝", "communication", "#EDE9FE"),
    ("comm_agree",        "I agree",      "👍", "communication", "#E0F2FE"),
    ("comm_disagree",     "I disagree",   "👎", "communication", "#E0F2FE"),
    ("people_me",        "Me",        "🙍",  "people", "#FFF7ED"),
    ("people_mom",       "Mom",       "👩",  "people", "#FFF7ED"),
    ("people_dad",       "Dad",       "👨",  "people", "#FFF7ED"),
    ("people_teacher",   "Teacher",   "👩‍🏫","people", "#FFF7ED"),
    ("people_friend",    "Friend",    "🧑",  "people", "#FFF7ED"),
    ("people_nurse",     "Nurse",     "🩺",  "people", "#FFEDD5"),
    ("people_classmate", "Classmate", "👫",  "people", "#FFF7ED"),
    ("people_principal", "Principal", "💼",  "people", "#FFEDD5"),
    ("people_aide",      "Aide",      "🤗",  "people", "#FFEDD5"),
]

def _seed_icons():
    db = SessionLocal()
    try:
        if db.query(IconLibrary).count() == 0:
            db.bulk_insert_mappings(IconLibrary, [
                {"id": r[0], "label": r[1], "emoji": r[2], "category": r[3], "bg": r[4]}
                for r in _ICON_SEED
            ])
            db.commit()
    finally:
        db.close()

threading.Thread(target=_seed_icons, daemon=True).start()

# ── Safe auto-migrations for existing DBs ────────────────────────────────────
_migrations = [
    ("session_participants", "left_at VARCHAR"),
    ("session_participants", "joined_at VARCHAR"),
    ("communication_requests", "resolved_at VARCHAR"),
    ("users",            "is_verified INTEGER DEFAULT 0"),
    ("student_profiles", "last_seen VARCHAR"),
    ("teacher_profiles", "first_name VARCHAR DEFAULT ''"),
    ("teacher_profiles", "last_name VARCHAR DEFAULT ''"),
    ("teacher_profiles", "display_name VARCHAR DEFAULT ''"),
    ("teacher_profiles", "contact_number VARCHAR DEFAULT ''"),
    ("teacher_profiles", "room_section VARCHAR DEFAULT ''"),
    ("teacher_profiles", "department VARCHAR DEFAULT ''"),
    ("teacher_profiles", "grade_handled VARCHAR DEFAULT ''"),
    ("teacher_profiles", "organization VARCHAR DEFAULT ''"),
    ("teacher_profiles", "bio VARCHAR DEFAULT ''"),
    ("cc_messages",      "teacher_id INTEGER"),
    ("class_sessions",   "is_active BOOLEAN DEFAULT 1"),
    ("cc_messages",      "session_id INTEGER"),
    ("aac_logs",         "session_id INTEGER"),
    ("class_sessions",   "ended_reason VARCHAR"),
    ("class_sessions",   "ended_at VARCHAR"),
    ("aac_logs",         "icon_sequence VARCHAR"),
    ("aac_logs",         "student_name VARCHAR"),
]
for _table, _col in _migrations:
    try:
        with engine.connect() as _conn:
            _conn.execute(text(f"ALTER TABLE {_table} ADD COLUMN {_col}"))
            _conn.commit()
    except Exception:
        pass

# Drop the unique constraint on class_sessions.teacher_id so each session
# gets its own row.  Needed for existing databases.
try:
    with engine.connect() as _conn:
        if DATABASE_URL.startswith("sqlite"):
            _row = _conn.execute(text(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='class_sessions'"
            )).fetchone()
            if _row and "UNIQUE" in (_row[0] or "").upper():
                _conn.execute(text("""
                    CREATE TABLE class_sessions_v2 (
                        id         INTEGER NOT NULL PRIMARY KEY,
                        teacher_id INTEGER REFERENCES teacher_profiles(id) ON DELETE CASCADE,
                        session_code VARCHAR,
                        is_active  BOOLEAN DEFAULT 1,
                        started_at VARCHAR
                    )
                """))
                _conn.execute(text(
                    "INSERT INTO class_sessions_v2 "
                    "SELECT id, teacher_id, session_code, is_active, started_at "
                    "FROM class_sessions"
                ))
                _conn.execute(text("DROP TABLE class_sessions"))
                _conn.execute(text("ALTER TABLE class_sessions_v2 RENAME TO class_sessions"))
                _conn.commit()
        else:
            _conn.execute(text(
                "ALTER TABLE class_sessions "
                "DROP CONSTRAINT IF EXISTS class_sessions_teacher_id_key"
            ))
            _conn.commit()
except Exception as _e:
    print(f"[migration] class_sessions unique removal: {_e}")


# ─────────────────────────────────────────────
# 3. SCHEMAS
# ─────────────────────────────────────────────

class RegisterSchema(BaseModel):
    username: str
    email:    EmailStr
    password: str
    status:   str = "STUDENT"

class LoginSchema(BaseModel):
    identifier: str
    password:   str

class ProfileUpdate(BaseModel):
    first_name:      Optional[str] = None
    last_name:       Optional[str] = None
    bio:             Optional[str] = None
    grade_level:     Optional[str] = None
    disability_type: Optional[str] = None

class ProfileUpdateSchema(BaseModel):
    username:       Optional[str]      = None
    email:          Optional[EmailStr] = None
    first_name:     Optional[str]      = None
    last_name:      Optional[str]      = None
    display_name:   Optional[str]      = None
    contact_number: Optional[str]      = None
    room_section:   Optional[str]      = None
    department:     Optional[str]      = None
    grade_handled:  Optional[str]      = None
    organization:   Optional[str]      = None
    bio:            Optional[str]      = None

class BroadcastSchema(BaseModel):
    text:    str
    speaker: str = "teacher"

class AACLogSchema(BaseModel):
    icon_id:      str
    icon_label:   str
    message:      Optional[str] = None
    session_code: Optional[str] = None
    icon_sequence: Optional[list[str]] = None   # icon_ids of a sent message, in tap order

class RequestCreateSchema(BaseModel):
    request_type: str
    note:         Optional[str] = None
    session_code: Optional[str] = None

class RequestStatusSchema(BaseModel):
    status: str

class TTSSchema(BaseModel):
    text: str


class SessionLogSchema(BaseModel):
    session_code: str
    icon_id: str
    icon_label: str

class JoinSessionSchema(BaseModel):
    code: str

# ─────────────────────────────────────────────
# 4. HELPERS & DEPENDENCIES
# ─────────────────────────────────────────────

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_access_token(data: dict) -> str:
    payload = {**data, "exp": dt.datetime.utcnow() + dt.timedelta(days=7)}
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User:
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        payload = jwt.decode(auth.split(" ")[1], SECRET_KEY, algorithms=[ALGORITHM])
        user = db.query(User).filter(User.id == payload.get("user_id")).first()
        if not user:
            raise HTTPException(status_code=401, detail="User not found")
        return user
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


def _make_code(n: int = 6) -> str:
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=n))


# ─────────────────────────────────────────────
# 5. ICON LIBRARY
# ─────────────────────────────────────────────

@app.get("/api/icons/")
def list_icons(category: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(IconLibrary)
    if category:
        q = q.filter(IconLibrary.category == category)
    return [
        {"id": i.id, "label": i.label, "emoji": i.emoji, "category": i.category, "bg": i.bg}
        for i in q.order_by(IconLibrary.id).all()
    ]


# ─────────────────────────────────────────────
# 6. AUTH
# ─────────────────────────────────────────────

@app.post("/api/auth/register/")
def register(data: RegisterSchema, db: Session = Depends(get_db)):
    if db.query(User).filter(
        (User.username == data.username) | (User.email == data.email)
    ).first():
        raise HTTPException(status_code=400, detail="Username or email already taken")

    try:
        hashed_pw = pwd_context.hash(data.password)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Password hashing failed: {str(e)}")

    user = User(
        username        = data.username,
        email           = str(data.email),
        hashed_password = hashed_pw,
        status          = data.status,
        is_verified     = 1,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    try:
        if user.status == "TEACHER":
            if not db.query(TeacherProfile).filter_by(user_id=user.id).first():
                db.add(TeacherProfile(user_id=user.id))
        else:
            if not db.query(StudentProfile).filter_by(user_id=user.id).first():
                db.add(StudentProfile(user_id=user.id))
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"[register] profile warning: {e}")

    return {
        "message": "Account created! You can now sign in.",
        "email": user.email,
    }

class ResendOTPSchema(BaseModel):
    email: str


@app.post("/api/auth/forgot-password/")
def forgot_password(data: ResendOTPSchema, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == data.email).first()
    if not user:
        raise HTTPException(status_code=404, detail="No account found with that email.")
    code = str(random.randint(100000, 999999))
    expires = dt.datetime.utcnow() + dt.timedelta(minutes=30)
    db.query(OTPToken).filter(OTPToken.email == user.email).delete()
    db.add(OTPToken(email=user.email, code=code, expires_at=expires.isoformat()))
    db.commit()
    print(f"[FORGOT PASSWORD OTP] {user.email} → {code}")
    return {"message": "Reset code sent to your email."}


class ResetPasswordSchema(BaseModel):
    email: str
    code: str
    new_password: str


@app.post("/api/auth/reset-password/")
def reset_password(data: ResetPasswordSchema, db: Session = Depends(get_db)):
    record = (
        db.query(OTPToken)
        .filter(OTPToken.email == data.email, OTPToken.used == False)
        .order_by(OTPToken.id.desc())
        .first()
    )
    if not record:
        raise HTTPException(status_code=400, detail="No reset code found. Please request a new one.")
    if dt.datetime.utcnow() > dt.datetime.fromisoformat(record.expires_at):
        db.delete(record)
        db.commit()
        raise HTTPException(status_code=400, detail="Code expired. Please request a new one.")
    if record.code != data.code:
        raise HTTPException(status_code=400, detail="Invalid code.")
    if len(data.new_password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    user = db.query(User).filter(User.email == data.email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")
    user.hashed_password = pwd_context.hash(data.new_password)
    record.used = True
    db.commit()
    return {"message": "Password reset successfully. You can now sign in."}




@app.post("/api/auth/login/")
def login(data: LoginSchema, db: Session = Depends(get_db)):
    user = db.query(User).filter(
        (User.username == data.identifier) | (User.email == data.identifier)
    ).first()
    if not user or not pwd_context.verify(data.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return {"access_token": create_access_token({"user_id": user.id}), "status": user.status}

# ─────────────────────────────────────────────
# 6. PROFILE
# ─────────────────────────────────────────────

@app.get("/api/profile/me")
def get_profile(current_user: User = Depends(get_current_user)):
    if current_user.status == "TEACHER":
        p = current_user.teacher_profile
        return {
            "id": current_user.id, "username": current_user.username,
            "email": current_user.email, "status": current_user.status,
            "first_name": p.first_name if p else "",
            "last_name":  p.last_name  if p else "",
            "display_name": p.display_name if p else "",
            "department":   p.department   if p else "",
            "grade_handled":p.grade_handled if p else "",
            "room_section": p.room_section  if p else "",
            "bio":          p.bio           if p else "",
        }

    p = current_user.student_profile
    teacher_name, teacher_id = "", None
    if p and p.instructor_id and p.instructor:
        ins = p.instructor
        teacher_name = ins.first_name or ins.display_name or "Teacher"
        teacher_id   = ins.user_id
    return {
        "id": current_user.id, "username": current_user.username,
        "email": current_user.email, "status": current_user.status,
        "first_name":      p.first_name      if p else "",
        "last_name":       p.last_name       if p else "",
        "grade_level":     p.grade_level     if p else "",
        "disability_type": p.disability_type if p else "",
        "bio":             p.bio             if p else "",
        "teacher_name":    teacher_name,
        "teacher_id":      teacher_id,
    }


@app.put("/api/profile/me")
def update_profile(
    data: ProfileUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    p = db.query(StudentProfile).filter_by(user_id=current_user.id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Profile not found")
    for field in ("first_name","last_name","bio","grade_level","disability_type"):
        val = getattr(data, field)
        if val is not None:
            setattr(p, field, val)
    db.commit()
    return {"message": "Profile updated"}


@app.patch("/api/users/me/")
def update_me(
    data: ProfileUpdateSchema,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if data.username: current_user.username = data.username
    if data.email:    current_user.email    = data.email
    p = current_user.teacher_profile
    if p:
        for f in ("first_name","last_name","display_name","contact_number",
                  "room_section","department","grade_handled","organization","bio"):
            v = getattr(data, f, None)
            if v is not None:
                setattr(p, f, v)
    db.commit()
    return {"message": "Profile updated"}


class ChangePasswordSchema(BaseModel):
    current_password: str
    new_password:     str

@app.post("/api/auth/change-password/")
def change_password(
    data: ChangePasswordSchema,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if not pwd_context.verify(data.current_password, current_user.hashed_password):
        raise HTTPException(status_code=400, detail="Current password is incorrect.")
    if len(data.new_password) < 8:
        raise HTTPException(status_code=400, detail="New password must be at least 8 characters.")
    current_user.hashed_password = pwd_context.hash(data.new_password)
    db.commit()
    return {"message": "Password updated successfully."}


@app.get("/api/users/me/")
def get_me(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    if current_user.status == "TEACHER":
        p = current_user.teacher_profile
        return {
            "id":             current_user.id,
            "username":       current_user.username,
            "email":          current_user.email,
            "status":         current_user.status,
            "display_name":   p.display_name   if p else "",
            "first_name":     p.first_name     if p else "",
            "last_name":      p.last_name      if p else "",
            "contact_number": p.contact_number if p else "",
            "room_section":   p.room_section   if p else "",
            "department":     p.department     if p else "",
            "grade_handled":  p.grade_handled  if p else "",
            "organization":   p.organization   if p else "",
            "bio":            p.bio            if p else "",
        }
    p = current_user.student_profile
    return {
        "id":         current_user.id,
        "username":   current_user.username,
        "email":      current_user.email,
        "status":     current_user.status,
        "first_name": p.first_name if p else "",
        "last_name":  p.last_name  if p else "",
    }


@app.delete("/api/profile/me")
def delete_account(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    db.delete(current_user)
    db.commit()
    return {"message": "Account deleted"}


# ─────────────────────────────────────────────
# 7. SESSION  (DB-backed — survives Render restarts)
# ─────────────────────────────────────────────

@app.post("/api/sessions/toggle")
def toggle_session(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.status != "TEACHER":
        raise HTTPException(status_code=403, detail="Teachers only")

    tp = current_user.teacher_profile
    if not tp:
        raise HTTPException(status_code=404, detail="No teacher profile")

    active = db.query(ClassSession).filter_by(teacher_id=tp.id, is_active=True).first()

    if active:
        # END the current session — mark it closed, keep its data
        active.is_active    = False
        active.ended_reason = "manual"
        active.ended_at     = dt.datetime.utcnow().isoformat()
        db.commit()
        return {"active": False, "session_code": None}
    else:
        # START — always create a brand-new row so each session has its own ID
        code     = _make_code()
        new_sess = ClassSession(
            teacher_id   = tp.id,
            session_code = code,
            is_active    = True,
            started_at   = dt.datetime.utcnow().isoformat(),
        )
        db.add(new_sess)
        db.commit()
        return {"active": True, "session_code": code}


@app.get("/api/sessions/teacher")
def check_teacher_session(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Teacher polls this on mount to restore session state after navigation."""
    if current_user.status != "TEACHER":
        raise HTTPException(status_code=403, detail="Teachers only")
    tp = current_user.teacher_profile
    if not tp:
        return {"active": False, "session_code": None}
    sess = db.query(ClassSession).filter_by(teacher_id=tp.id, is_active=True).first()
    if sess:
        return {"active": True, "session_code": sess.session_code}
    return {"active": False, "session_code": None}


@app.get("/api/sessions/check/{code}")
def check_session_code(code: str, db: Session = Depends(get_db)):
    """No-auth endpoint: mobile join screen pings this to verify the code before asking for a name."""
    sess = db.query(ClassSession).filter_by(session_code=code.upper(), is_active=True).first()
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found or no longer active.")
    tp = db.query(TeacherProfile).filter_by(id=sess.teacher_id).first()
    teacher_name = "Teacher"
    if tp:
        teacher_name = (
            tp.display_name
            or f"{tp.first_name} {tp.last_name}".strip()
            or (tp.user.username if tp.user else "")
            or "Teacher"
        )
    return {"active": True, "session_code": sess.session_code, "teacher_name": teacher_name}


@app.post("/api/sessions/join/")
def join_session(
    data: JoinSessionSchema,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Student enters a code to join a session — no roster assignment required."""
    code = data.code.strip().upper()
    sess = db.query(ClassSession).filter_by(session_code=code, is_active=True).first()
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found or no longer active")

    tp = db.query(TeacherProfile).filter_by(id=sess.teacher_id).first()
    teacher_name = "Teacher"
    if tp:
        teacher_name = (
            tp.display_name
            or f"{tp.first_name} {tp.last_name}".strip()
            or (tp.user.username if tp.user else "Teacher")
        )

    # Create a new row for every join (including rejoins) so the full
    # join/leave history is preserved in the session log.
    active = db.query(SessionParticipant).filter_by(
        session_id=sess.id, user_id=current_user.id
    ).filter(SessionParticipant.left_at.is_(None)).first()
    if not active:
        db.add(SessionParticipant(session_id=sess.id, user_id=current_user.id))
    db.commit()

    return {
        "active": True,
        "session_code": sess.session_code,
        "teacher_name": teacher_name,
        "session_id": sess.id,
    }


class AnonJoinSchema(BaseModel):
    code: str
    name: Optional[str] = None      # display name the student types on the join screen
    device_id: Optional[str] = None # stable per-device ID stored in mobile AsyncStorage

@app.post("/api/sessions/join-anonymous/")
def join_anonymous(data: AnonJoinSchema, db: Session = Depends(get_db)):
    """No-login entry: creates a temporary anonymous student, joins the session, returns a JWT.
    If device_id is supplied and the same device already has an anonymous account, that account
    is reused (preventing duplicate ghost students when the student taps 'join' multiple times)."""
    code = data.code.strip().upper()
    sess = db.query(ClassSession).filter_by(session_code=code, is_active=True).first()
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found or no longer active.")

    display = (data.name or "Student").strip() or "Student"

    # ── Dedup: reuse existing anonymous account for this device ───────────────
    existing_user = None
    if data.device_id:
        anon_username = f"anon_{data.device_id}"
        existing_user = db.query(User).filter_by(username=anon_username, status="STUDENT").first()

    if existing_user:
        # Update display name in case the student typed a different name this time
        profile = db.query(StudentProfile).filter_by(user_id=existing_user.id).first()
        if profile:
            profile.first_name = display

        part = db.query(SessionParticipant).filter_by(
            session_id=sess.id, user_id=existing_user.id
        ).first()
        if part:
            if part.left_at:
                part.left_at = None  # student left and is now rejoining
                first_join = True
            else:
                first_join = False   # already in session — no duplicate notification
        else:
            db.add(SessionParticipant(session_id=sess.id, user_id=existing_user.id))
            first_join = True

        user = existing_user
    else:
        # ── New anonymous user ────────────────────────────────────────────────
        anon_id  = data.device_id or _make_code(10)
        username = f"anon_{anon_id}"
        user = User(
            username=username,
            email=f"{username}@vocalink.anon",
            hashed_password=pwd_context.hash(_make_code(24)),
            status="STUDENT",
            is_verified=1,
        )
        db.add(user)
        db.flush()

        profile = StudentProfile(user_id=user.id, first_name=display)
        db.add(profile)
        db.flush()

        db.add(SessionParticipant(session_id=sess.id, user_id=user.id))
        first_join = True

    # Notify teacher only on the very first join (not on reconnects)
    if first_join:
        db.add(CCMessage(
            teacher_id = sess.teacher_id,
            session_id = sess.id,
            text       = f"[JOIN] {display} has joined the session.",
            speaker    = "system",
            sent_at    = dt.datetime.utcnow().isoformat(),
        ))
    db.commit()

    token = jwt.encode(
        {"user_id": user.id, "exp": dt.datetime.utcnow() + dt.timedelta(hours=12)},
        SECRET_KEY, algorithm=ALGORITHM,
    )
    return {
        "token": token,
        "session_code": sess.session_code,
        "user_id": user.id,
        "display_name": display,
    }


@app.post("/api/sessions/leave/")
def leave_session(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Student explicitly leaves — marks left_at so they disappear from participants list."""
    now = dt.datetime.utcnow().isoformat()
    # Find any active session they're in and mark them as left
    rows = db.query(SessionParticipant).filter_by(user_id=current_user.id).filter(
        SessionParticipant.left_at.is_(None)
    ).all()
    for row in rows:
        row.left_at = now
    db.commit()
    return {"ok": True}


@app.get("/api/sessions/active/participants/")
def get_active_participants(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Return students in the teacher's active session.

    Merges two sources so retroactive/pre-tracking students still appear:
    1. session_participants rows (explicit join via code)
    2. aac_logs for this session (inferred — student was active even without explicit record)
    Uses user_id as the stable 'id' so deduplication is consistent across sources.
    """
    if current_user.status != "TEACHER":
        raise HTTPException(status_code=403, detail="Teachers only")
    tp = current_user.teacher_profile
    if not tp:
        return []
    sess = db.query(ClassSession).filter_by(teacher_id=tp.id, is_active=True).first()
    if not sess:
        return []

    seen: dict = {}  # user_id → result row

    def _name(u: User) -> str:
        sp = getattr(u, "student_profile", None)
        name = ((sp.first_name or "") + " " + (sp.last_name or "")).strip() if sp else ""
        return name or u.username or "Student"

    # Source 1: explicit join records (exclude students who have left)
    all_participant_records = db.query(SessionParticipant).filter_by(session_id=sess.id).all()
    explicitly_tracked_ids  = {p.user_id for p in all_participant_records}

    for p in sorted(all_participant_records, key=lambda x: x.joined_at or ""):
        if p.left_at is not None:
            continue  # student called leave — exclude them
        u = db.query(User).filter_by(id=p.user_id).first()
        if not u:
            continue
        seen[p.user_id] = {
            "id":        p.user_id,
            "user_id":   p.user_id,
            "name":      _name(u),
            "joined_at": p.joined_at,
        }

    # Source 2: infer from AAC activity ONLY for students with no explicit join record.
    # Students who have a record (even a left one) are intentionally excluded — their
    # join/leave state is already tracked; we must not re-add them from old log entries.
    for log in db.query(AACLog).filter_by(session_id=sess.id).order_by(AACLog.tapped_at).all():
        if log.user_id in seen or log.user_id in explicitly_tracked_ids:
            continue
        u = db.query(User).filter_by(id=log.user_id).first()
        if not u or u.status == "TEACHER":
            continue
        seen[log.user_id] = {
            "id":        log.user_id,
            "user_id":   log.user_id,
            "name":      _name(u),
            "joined_at": log.tapped_at,
        }

    return sorted(seen.values(), key=lambda r: r["joined_at"])


@app.get("/api/sessions/all/")
def list_sessions(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Web LiveCC page: list all teacher sessions for the session selector."""
    if current_user.status != "TEACHER":
        raise HTTPException(status_code=403, detail="Teachers only")
    tp = current_user.teacher_profile
    if not tp:
        return []
    sessions = (
        db.query(ClassSession)
        .filter_by(teacher_id=tp.id)
        .order_by(ClassSession.started_at.desc())
        .limit(50)
        .all()
    )
    return [
        {"id": s.id, "session_code": s.session_code,
         "started_at": s.started_at, "is_active": s.is_active,
         "ended_reason": s.ended_reason}
        for s in sessions
    ]


@app.get("/api/sessions/{session_id}/log/")
def get_session_log(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Full chronological log for a session: teacher CC + student AAC taps + student typed replies."""
    if current_user.status != "TEACHER":
        raise HTTPException(status_code=403, detail="Teachers only")
    tp = current_user.teacher_profile
    if not tp:
        raise HTTPException(status_code=404, detail="No teacher profile")
    sess = db.query(ClassSession).filter_by(id=session_id, teacher_id=tp.id).first()
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")

    cc_msgs = (
        db.query(CCMessage)
        .filter_by(session_id=session_id)
        .order_by(CCMessage.sent_at.asc())
        .all()
    )

    aac_logs = (
        db.query(AACLog)
        .filter(AACLog.session_id == session_id)
        .order_by(AACLog.tapped_at.asc())
        .all()
    )

    participants = (
        db.query(SessionParticipant)
        .filter_by(session_id=session_id)
        .order_by(SessionParticipant.joined_at.asc())
        .all()
    )

    all_user_ids = list({l.user_id for l in aac_logs} | {p.user_id for p in participants})
    name_map = _build_student_name_map(db, all_user_ids) if all_user_ids else {}

    entries = []
    for m in cc_msgs:
        ts = m.sent_at or ""
        entries.append({
            "type":     "cc",
            "id":       f"cc-{m.id}",
            "sort_key": ts,
            "time":     ts[11:16] if len(ts) > 15 else ts,
            "speaker":  "Teacher",
            "text":     m.text,
        })
    for l in aac_logs:
        ts = l.tapped_at or ""
        entries.append({
            "type":     "aac",
            "id":       f"aac-{l.id}",
            "sort_key": ts,
            "time":     ts[11:16] if len(ts) > 15 else ts,
            "speaker":  name_map.get(l.user_id, f"Student #{l.user_id}"),
            "text":     l.message or l.icon_label,
            "icon_id":  l.icon_id,
        })
    for p in participants:
        ts = p.joined_at or ""
        name = name_map.get(p.user_id, f"Student #{p.user_id}")
        entries.append({
            "type":       "event",
            "id":         f"event-join-{p.user_id}-{ts}",
            "sort_key":   ts,
            "time":       ts[11:16] if len(ts) > 15 else ts,
            "speaker":    "System",
            "text":       f"{name} joined the session",
            "event_kind": "join",
        })
        if p.left_at:
            ts_left = p.left_at
            entries.append({
                "type":       "event",
                "id":         f"event-leave-{p.user_id}-{ts_left}",
                "sort_key":   ts_left,
                "time":       ts_left[11:16] if len(ts_left) > 15 else ts_left,
                "speaker":    "System",
                "text":       f"{name} left the session",
                "event_kind": "leave",
            })
    entries.sort(key=lambda e: e["sort_key"])

    return {
        "session_id":   sess.id,
        "session_code": sess.session_code,
        "started_at":   sess.started_at,
        "ended_at":     sess.ended_at,
        "is_active":    sess.is_active,
        "ended_reason": sess.ended_reason,
        "entries":      entries,
    }


@app.get("/api/sessions/student")
def check_student_session(
    session_code: str = "",
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Student polls this to check if a session is still active (code-based only)."""
    if current_user.status != "STUDENT":
        return {"active": False}

    if not session_code:
        return {"active": False}

    sess = db.query(ClassSession).filter_by(session_code=session_code.upper(), is_active=True).first()
    if not sess:
        # Session inactive — look up ended_reason so the student can show the right message
        ended = (
            db.query(ClassSession)
            .filter_by(session_code=session_code.upper(), is_active=False)
            .order_by(ClassSession.started_at.desc())
            .first()
        )
        return {"active": False, "ended_reason": ended.ended_reason if ended else None}
    tp = db.query(TeacherProfile).filter_by(id=sess.teacher_id).first()
    teacher_name = "Teacher"
    if tp:
        teacher_name = (
            tp.display_name
            or f"{tp.first_name} {tp.last_name}".strip()
            or (tp.user.username if tp.user else "Teacher")
        )
    return {"active": True, "session_code": sess.session_code, "teacher_name": teacher_name}


@app.get("/api/sessions/student/current")
def get_current_student_session(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Returns the active session the student is currently joined to, if any.
    Used on app start / login to auto-restore session state."""
    if current_user.status != "STUDENT":
        return {"session_code": None, "active": False}

    row = (
        db.query(ClassSession)
        .join(SessionParticipant, SessionParticipant.session_id == ClassSession.id)
        .filter(
            SessionParticipant.user_id == current_user.id,
            SessionParticipant.left_at.is_(None),
            ClassSession.is_active == True,
        )
        .first()
    )

    if not row:
        return {"session_code": None, "active": False}

    return {"session_code": row.session_code, "active": True}


# ─────────────────────────────────────────────
# 8. BROADCAST  (teacher types → saved to DB instantly)
# ─────────────────────────────────────────────

@app.post("/api/broadcast/")
def broadcast_to_students(
    data: BroadcastSchema,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.status != "TEACHER":
        raise HTTPException(status_code=403, detail="Teachers only")

    tp = current_user.teacher_profile
    sess = db.query(ClassSession).filter_by(teacher_id=tp.id, is_active=True).first()
    if not sess:
        raise HTTPException(status_code=400, detail="No active session — start class first")

    msg = CCMessage(
        teacher_id = tp.id,
        session_id = sess.id,
        text       = data.text,
        speaker    = data.speaker,
        sent_at    = dt.datetime.utcnow().isoformat(),
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return {"id": msg.id, "message": "Broadcasted"}


@app.post("/api/broadcast/audio/")
async def broadcast_audio(
    audio: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Teacher sends a raw audio clip → transcribed by HuggingFace STT →
    saved as a CCMessage for the active session.
    Returns {"id": <msg_id>, "text": <transcript>} on success.
    """
    if current_user.status != "TEACHER":
        raise HTTPException(status_code=403, detail="Teachers only")

    tp = current_user.teacher_profile
    sess = db.query(ClassSession).filter_by(teacher_id=tp.id, is_active=True).first()
    if not sess:
        raise HTTPException(status_code=400, detail="No active session — start class first")

    if not HF_TOKEN:
        raise HTTPException(status_code=503, detail="HuggingFace token not configured")

    audio_bytes = await audio.read()
    hf_resp = requests.post(HF_API_URL, headers=HF_HEADERS, data=audio_bytes, timeout=30)
    out = hf_resp.json()

    if hf_resp.status_code == 503 or (isinstance(out, dict) and "estimated_time" in out):
        raise HTTPException(
            status_code=503,
            detail=f"STT model warming up, retry in {out.get('estimated_time', 20):.0f}s",
        )
    if hf_resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"STT error: {out}")

    if isinstance(out, list) and out:
        transcript = out[0].get("text", "").strip()
    else:
        transcript = (out.get("text", "") if isinstance(out, dict) else str(out)).strip()

    if not transcript:
        raise HTTPException(status_code=422, detail="No speech detected in audio")

    msg = CCMessage(
        teacher_id = tp.id,
        session_id = sess.id,
        text       = transcript,
        speaker    = "teacher",
        sent_at    = dt.datetime.utcnow().isoformat(),
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return {"id": msg.id, "text": transcript}


# ─────────────────────────────────────────────
# 9. CAPTION POLLING  (both teacher feed + student feed)
# Students AND teacher call this to get a merged, time-ordered feed of
# teacher captions (CCMessage) + student AAC taps (AACLog) for the current
# active session.
#
# `since` is an ISO timestamp cursor (not an id) so both tables can share
# one ordering. Each returned item's `id` is a prefixed string ("cc-12" /
# "aac-7") to keep them unique across both source tables.
# ─────────────────────────────────────────────

@app.get("/api/cc/messages/")
def get_cc_messages(
    since: str = "",
    session_code: str = "",
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.status == "STUDENT":
        if not session_code:
            return []
        sess = db.query(ClassSession).filter_by(session_code=session_code.upper(), is_active=True).first()
        if not sess:
            return []
        # Exclude system messages ([JOIN] etc.) — students only see actual teacher speech
        cc_q  = db.query(CCMessage).filter(
            CCMessage.session_id == sess.id,
            CCMessage.speaker != "system",
        )
        aac_q = db.query(AACLog).filter(AACLog.session_id == sess.id)
    else:
        # Teacher live-room: scope to current active session only
        tp = current_user.teacher_profile
        sess = db.query(ClassSession).filter_by(teacher_id=tp.id, is_active=True).first()
        if not sess:
            return []
        cc_q  = db.query(CCMessage).filter(CCMessage.session_id == sess.id)
        aac_q = db.query(AACLog).filter(AACLog.session_id == sess.id)

    if since:
        cc_q  = cc_q.filter(CCMessage.sent_at > since)
        aac_q = aac_q.filter(AACLog.tapped_at > since)

    cc_msgs  = cc_q.order_by(CCMessage.sent_at.asc()).limit(30).all()
    aac_logs = aac_q.order_by(AACLog.tapped_at.asc()).limit(30).all()

    aac_user_ids = list({l.user_id for l in aac_logs})
    name_map = _build_student_name_map(db, aac_user_ids) if aac_user_ids else {}

    items = []
    for m in cc_msgs:
        items.append({
            "id":          f"cc-{m.id}",
            "text":        m.text,
            "speaker":     "teacher",
            "sender_name": "Teacher",
            "sent_at":     m.sent_at,
        })
    for l in aac_logs:
        items.append({
            "id":          f"aac-{l.id}",
            "text":        l.message or l.icon_label,
            "speaker":     "student",
            "sender_name": name_map.get(l.user_id, f"Student #{l.user_id}"),
            "sent_at":     l.tapped_at,
        })

    items.sort(key=lambda x: x["sent_at"])
    return items[:40]


# ─────────────────────────────────────────────
# 10. DIRECT MESSAGES
# ─────────────────────────────────────────────


# ─────────────────────────────────────────────
# 11. ROSTER MANAGEMENT
# ─────────────────────────────────────────────

@app.post("/api/presence/")
def update_presence(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    profile = db.query(StudentProfile).filter(StudentProfile.user_id == current_user.id).first()
    if profile:
        profile.last_seen = dt.datetime.utcnow().isoformat()
        db.commit()
    return {"message": "Presence updated"}

@app.get("/api/teacher/students/")
def get_my_students(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    if current_user.status != "TEACHER":
        raise HTTPException(status_code=403, detail="Teachers only")
    profile = current_user.teacher_profile
    if not profile:
        raise HTTPException(status_code=404, detail="Teacher profile not found")

    now = dt.datetime.utcnow()
    result = []
    for s in profile.students:
        is_online = False
        if s.last_seen:
            try:
                last = dt.datetime.fromisoformat(s.last_seen)
                is_online = (now - last).total_seconds() < 120
            except Exception:
                pass
        result.append({
            "id": s.user_id,
            "username": s.user.username,
            "first_name": s.first_name or "",
            "last_name": s.last_name or "",
            "is_online": is_online,
            "status": "online" if is_online else "idle",
        })
    return result


@app.get("/api/users/all-students/")
def get_all_students(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    if current_user.status != "TEACHER":
        raise HTTPException(status_code=403, detail="Teachers only")
    return [
        {"id": s.user_id, "username": s.user.username,
         "first_name": s.first_name or "", "last_name": s.last_name or "",
         "assigned": s.instructor_id is not None}
        for s in db.query(StudentProfile).join(User).all()
    ]


@app.post("/api/teacher/students/{user_id}")
def add_student(user_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    if current_user.status != "TEACHER":
        raise HTTPException(status_code=403, detail="Teachers only")
    s = db.query(StudentProfile).filter_by(user_id=user_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="Student not found")
    s.instructor_id = current_user.teacher_profile.id
    db.commit()
    return {"message": "Student added"}


@app.delete("/api/teacher/students/{user_id}")
def remove_student(user_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    s = db.query(StudentProfile).filter_by(user_id=user_id).first()
    if not s:
        raise HTTPException(status_code=404, detail="Student not found")
    s.instructor_id = None
    db.commit()
    return {"message": "Student removed"}


# ─────────────────────────────────────────────
# 12. AAC LOGS
# ─────────────────────────────────────────────

@app.post("/api/logs/")
def log_icon_tap(data: AACLogSchema, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    session_id = None
    if current_user.status == "STUDENT" and data.session_code:
        sess = db.query(ClassSession).filter_by(
            session_code=data.session_code.upper(), is_active=True
        ).first()
        if sess:
            session_id = sess.id
    sp = db.query(StudentProfile).filter_by(user_id=current_user.id).first()
    student_name = (sp.first_name or "").strip() if sp else ""

    db.add(AACLog(
        user_id      = current_user.id,
        session_id   = session_id,
        student_name = student_name or None,
        icon_id      = data.icon_id,
        icon_label   = data.icon_label,
        message      = data.message,
        icon_sequence = json.dumps(data.icon_sequence) if data.icon_sequence else None,
        tapped_at    = dt.datetime.utcnow().isoformat(),
    ))
    db.commit()
    return {"message": "Log saved"}

# ─────────────────────────────────────────────
# 12.6  COMMUNICATION REQUESTS
# ─────────────────────────────────────────────

@app.post("/api/requests/")
def create_request(
    data: RequestCreateSchema,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.status != "STUDENT":
        raise HTTPException(status_code=403, detail="Students only")

    sp = db.query(StudentProfile).filter_by(user_id=current_user.id).first()
    if not sp:
        raise HTTPException(status_code=404, detail="Student profile not found")

    session_id = None
    if data.session_code:
        sess = db.query(ClassSession).filter_by(
            session_code=data.session_code.upper(), is_active=True
        ).first()
        if sess:
            session_id = sess.id

    req = CommunicationRequest(
        student_id   = sp.id,
        session_id   = session_id,
        request_type = data.request_type,
        note         = data.note,
        status       = "pending",
        created_at   = dt.datetime.utcnow().isoformat(),
    )
    db.add(req)
    db.commit()
    db.refresh(req)
    return {"message": "Request sent", "id": req.id}


@app.get("/api/requests/{request_id}/status/")
def get_request_status(
    request_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Student polls this to find out if the teacher acknowledged their request."""
    if current_user.status != "STUDENT":
        raise HTTPException(status_code=403, detail="Students only")
    sp = db.query(StudentProfile).filter_by(user_id=current_user.id).first()
    if not sp:
        raise HTTPException(status_code=404, detail="Not found")
    req = db.query(CommunicationRequest).filter_by(id=request_id, student_id=sp.id).first()
    if not req:
        raise HTTPException(status_code=404, detail="Not found")
    return {"id": req.id, "status": req.status}


@app.get("/api/requests/active/")
def get_active_requests(
    since: int = 0,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.status != "TEACHER":
        raise HTTPException(status_code=403, detail="Teachers only")
    tp = current_user.teacher_profile
    if not tp:
        return []

    # Only surface requests from the currently active session
    sess = db.query(ClassSession).filter_by(teacher_id=tp.id, is_active=True).first()
    if not sess:
        return []

    reqs = (
        db.query(CommunicationRequest)
        .filter(
            CommunicationRequest.session_id == sess.id,
            CommunicationRequest.status != "resolved",
        )
        .order_by(CommunicationRequest.created_at.asc())
        .all()
    )

    # Build name map from the actual requests' student profiles
    sp_ids = list({r.student_id for r in reqs})
    student_profiles = {sp.id: sp for sp in db.query(StudentProfile).filter(StudentProfile.id.in_(sp_ids)).all()} if sp_ids else {}
    user_ids = [sp.user_id for sp in student_profiles.values()]
    name_map = _build_student_name_map(db, user_ids) if user_ids else {}

    result = []
    for r in reqs:
        sp = student_profiles.get(r.student_id)
        student_name = name_map.get(sp.user_id, f"Student #{r.student_id}") if sp else f"Student #{r.student_id}"
        result.append({
            "id": r.id,
            "student_id": r.student_id,
            "student_name": student_name,
            "request_type": r.request_type,
            "status": r.status,
            "note": r.note,
            "created_at": r.created_at,
        })
    return result


@app.patch("/api/requests/{request_id}/")
def update_request_status(
    request_id: int,
    data: RequestStatusSchema,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.status != "TEACHER":
        raise HTTPException(status_code=403, detail="Teachers only")

    req = db.query(CommunicationRequest).filter_by(id=request_id).first()
    if not req:
        raise HTTPException(status_code=404, detail="Request not found")

    req.status = data.status
    if data.status == "resolved":
        req.resolved_at = dt.datetime.utcnow().isoformat()
    db.commit()
    return {"message": "Updated"}

@app.post("/api/sessions/log/")
def log_to_session(
    data: SessionLogSchema,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.status != "STUDENT":
        raise HTTPException(status_code=403, detail="Students only")

    sess = db.query(ClassSession).filter_by(
        session_code=data.session_code.upper(), is_active=True
    ).first()
    if not sess:
        raise HTTPException(status_code=400, detail="Session not found or no longer active")

    db.add(AACLog(
        user_id    = current_user.id,
        session_id = sess.id,
        icon_id    = data.icon_id,
        icon_label = data.icon_label,
        message    = data.icon_label,
        tapped_at  = dt.datetime.utcnow().isoformat(),
    ))
    db.commit()
    return {"message": "Logged to session"}


@app.get("/api/logs/")
def get_logs(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    logs = db.query(AACLog).filter_by(user_id=current_user.id).order_by(AACLog.id.desc()).limit(50).all()
    return [{"id": l.id, "icon_id": l.icon_id, "icon_label": l.icon_label,
             "message": l.message, "tapped_at": l.tapped_at} for l in logs]


def _build_student_name_map(db: Session, student_user_ids: list) -> dict:
    """Return {user_id: display_name} for a list of student user IDs."""
    users    = {u.id: u for u in db.query(User).filter(User.id.in_(student_user_ids)).all()}
    profiles = {sp.user_id: sp for sp in
                db.query(StudentProfile).filter(StudentProfile.user_id.in_(student_user_ids)).all()}
    result = {}
    for uid in student_user_ids:
        sp   = profiles.get(uid)
        u    = users.get(uid)
        name = ((sp.first_name or "") + " " + (sp.last_name or "")).strip() if sp else ""
        result[uid] = name or (u.username if u else f"Student #{uid}")
    return result


def _format_log(l: AACLog, name_map: dict) -> dict:
    return {
        "id":           l.id,
        "user_id":      l.user_id,
        "student_name": name_map.get(l.user_id, f"Student #{l.user_id}"),
        "icon_id":      l.icon_id,
        "icon_label":   l.icon_label,
        "message":      l.message,
        "tapped_at":    l.tapped_at,
    }


@app.get("/api/teacher/logs/")
def get_teacher_logs(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    """Web LiveCC page: full history of every student's AAC taps for this teacher."""
    if current_user.status != "TEACHER":
        raise HTTPException(status_code=403, detail="Teachers only")
    tp = current_user.teacher_profile
    if not tp:
        return []
    ids = [s.user_id for s in tp.students]
    if not ids:
        return []
    logs = (
        db.query(AACLog)
        .filter(AACLog.user_id.in_(ids))
        .order_by(AACLog.tapped_at.asc())
        .limit(500)
        .all()
    )
    name_map = _build_student_name_map(db, ids)
    return [_format_log(l, name_map) for l in logs]


@app.get("/api/sessions/logs/")
def get_session_logs(
    since: int = 0,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """AAC icon taps for the current active session; supports ?since=<last_id> for polling."""
    if current_user.status != "TEACHER":
        raise HTTPException(status_code=403, detail="Teachers only")
    tp = current_user.teacher_profile
    if not tp:
        return []
    sess = db.query(ClassSession).filter_by(teacher_id=tp.id, is_active=True).first()
    if not sess:
        return []
    logs = (
        db.query(AACLog)
        .filter(
            AACLog.session_id == sess.id,
            AACLog.id > since,
        )
        .order_by(AACLog.tapped_at.asc())
        .limit(200)
        .all()
    )
    ids = list({l.user_id for l in logs})
    name_map = _build_student_name_map(db, ids) if ids else {}
    return [_format_log(l, name_map) for l in logs]


# ─────────────────────────────────────────────
# 12.5  AAC Next-Icon Prediction (LSTM)
# ─────────────────────────────────────────────
#
# A trained LSTM (lstm_model.py) reads the whole sequence tapped so far and
# predicts the next icon. Weights come from train_lstm.py, which trains on
# sent board messages (aac_logs.icon_sequence) plus a seed set of classroom
# sentences. If the weights file is missing, the bigram heuristic below is
# used as a fallback.

_LSTM_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lstm_weights.npz")
try:
    from lstm_model import NextIconLSTM
    _LSTM = NextIconLSTM.load(_LSTM_PATH)
    print(f"[LSTM] Loaded next-icon model ({len(_LSTM.vocab) - 1} icons)")
except Exception as _e:
    _LSTM = None
    print(f"[LSTM] Model not loaded ({_e}); using bigram fallback")

# Hand-curated prior — common AAC phrase transitions for cold-start users (fallback only)
_PRIOR_TRANSITIONS = {
    "water":      [("please", 3), ("thankyou", 2), ("yes", 1)],
    "food":       [("please", 3), ("thankyou", 2), ("happy", 1)],
    "toilet":     [("please", 3), ("help", 2), ("teacher", 1)],
    "help":       [("please", 3), ("teacher", 2), ("question", 1)],
    "question":   [("teacher", 3), ("help", 2), ("please", 1)],
    "sick":       [("help", 3), ("medicine", 2), ("teacher", 1)],
    "sad":        [("help", 2), ("teacher", 2), ("please", 1)],
    "happy":      [("thankyou", 3), ("yes", 2), ("teacher", 1)],
    "angry":      [("stop", 3), ("help", 2), ("no", 1)],
    "scared":     [("help", 3), ("teacher", 2), ("please", 1)],
    "confused":   [("help", 3), ("question", 2), ("repeat", 1)],
    "done":       [("teacher", 3), ("yes", 2), ("happy", 1)],
    "repeat":     [("please", 3), ("question", 2), ("teacher", 1)],
    "teacher":    [("help", 2), ("question", 2), ("please", 1)],
    "understand": [("yes", 3), ("thankyou", 2), ("happy", 1)],
    "yes":        [("please", 2), ("thankyou", 2), ("teacher", 1)],
    "no":         [("please", 2), ("help", 1), ("stop", 1)],
    "please":     [("thankyou", 3), ("water", 1), ("help", 1)],
    "thankyou":   [("teacher", 2), ("happy", 2), ("yes", 1)],
    "wait":       [("please", 3), ("teacher", 2), ("yes", 1)],
    "stop":       [("please", 2), ("no", 2), ("help", 1)],
    "medicine":   [("please", 3), ("thankyou", 2), ("teacher", 1)],
    "rest":       [("please", 3), ("teacher", 2), ("thankyou", 1)],
    "bag":        [("please", 2), ("teacher", 2), ("thankyou", 1)],
}

# Default start-of-sequence suggestions (when no icons selected yet)
_START_SUGGESTIONS = ["water", "help", "teacher"]


class PredictNextSchema(BaseModel):
    sequence: list[str] = []   # list of icon_ids the user has tapped so far
    top_k: int          = 3


@app.post("/api/predict-next/")
def predict_next_icon(
    data: PredictNextSchema,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Next-icon prediction. Returns the top-K most likely next icon_ids given
    the current sequence, with the LSTM's probabilities as confidence.

    Fallback when the LSTM isn't loaded — a bigram heuristic combining:
      1) Personal transition history from this user's AACLog (weight 2x)
      2) Global popularity prior from all users (weight 1x)
      3) Hand-curated linguistic prior for cold start (weight 0.5x)
    """
    top_k = max(1, min(data.top_k, 5))

    if _LSTM is not None:
        ranked = _LSTM.predict(data.sequence, top_k)
        return {
            "predictions": [i for i, _ in ranked],
            "source": "lstm",
            "confidence": [round(p, 3) for _, p in ranked],
        }

    # Start of sequence → return defaults
    if not data.sequence:
        return {
            "predictions": _START_SUGGESTIONS[:top_k],
            "source": "start",
            "confidence": [0.4, 0.35, 0.25][:top_k],
        }

    last_icon = data.sequence[-1]
    scores: dict[str, float] = {}

    # 1) Personal history — bigram counts from this user's past taps
    recent_logs = (
        db.query(AACLog)
        .filter_by(user_id=current_user.id)
        .order_by(AACLog.id.desc())
        .limit(500)
        .all()
    )
    recent_logs.reverse()  # chronological order
    for i in range(len(recent_logs) - 1):
        if recent_logs[i].icon_id == last_icon:
            nxt = recent_logs[i + 1].icon_id
            if nxt and nxt != last_icon:
                scores[nxt] = scores.get(nxt, 0) + 2.0

    # 2) Global popularity — what does everyone tap after this icon?
    global_logs = (
        db.query(AACLog.icon_id)
        .order_by(AACLog.id.desc())
        .limit(2000)
        .all()
    )
    global_ids = [g[0] for g in global_logs if g[0]]
    global_ids.reverse()
    for i in range(len(global_ids) - 1):
        if global_ids[i] == last_icon:
            nxt = global_ids[i + 1]
            if nxt and nxt != last_icon:
                scores[nxt] = scores.get(nxt, 0) + 1.0

    # 3) Hand-curated prior for cold start
    for nxt, weight in _PRIOR_TRANSITIONS.get(last_icon, []):
        scores[nxt] = scores.get(nxt, 0) + 0.5 * weight

    # No predictions at all → fall back to start suggestions
    if not scores:
        return {
            "predictions": [i for i in _START_SUGGESTIONS if i != last_icon][:top_k],
            "source": "fallback",
            "confidence": [0.4, 0.35, 0.25][:top_k],
        }

    # Remove icons already in sequence so we don't repeat
    for sid in data.sequence:
        scores.pop(sid, None)

    if not scores:
        return {
            "predictions": [i for i in _START_SUGGESTIONS if i not in data.sequence][:top_k],
            "source": "exhausted",
            "confidence": [0.3, 0.25, 0.2][:top_k],
        }

    # Sort by score, take top K, normalize to confidence
    ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
    total  = sum(s for _, s in ranked) or 1.0
    return {
        "predictions": [i for i, _ in ranked],
        "source": "bigram-fallback",
        "confidence": [round(s / total, 3) for _, s in ranked],
    }


# ─────────────────────────────────────────────
# 13. TTS
# ─────────────────────────────────────────────

@app.post("/api/tts/")
def text_to_speech(data: TTSSchema, current_user: User = Depends(get_current_user)):
    try:
        from gtts import gTTS
        tts = gTTS(text=data.text, lang="en")
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)
        return StreamingResponse(buf, media_type="audio/mpeg",
                                 headers={"Content-Disposition": "inline; filename=tts.mp3"})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS failed: {e}")


# ─────────────────────────────────────────────
# 14. STT
# ─────────────────────────────────────────────

@app.post("/api/stt/")
async def speech_to_text(
    audio: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        audio_bytes = await audio.read()
        resp = requests.post(HF_API_URL, headers=HF_HEADERS, data=audio_bytes, timeout=30)
        out  = resp.json()
        if resp.status_code == 503 or (isinstance(out, dict) and "estimated_time" in out):
            return {"error": "Model warming up", "estimated_time": out.get("estimated_time", 20)}
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail=str(out))

        if isinstance(out, list) and out:
            text = out[0].get("text", "")
        else:
            text = out.get("text", str(out))

        # Auto-broadcast to active session so students receive it via polling
        if current_user.status == "TEACHER" and text:
            tp   = current_user.teacher_profile
            sess = db.query(ClassSession).filter_by(teacher_id=tp.id, is_active=True).first()
            if sess:
                msg = CCMessage(
                    teacher_id = tp.id,
                    session_id = sess.id,
                    text       = text,
                    speaker    = "teacher",
                    sent_at    = dt.datetime.utcnow().isoformat(),
                )
                db.add(msg)
                db.commit()
                db.refresh(msg)
                return {"text": text, "broadcast_id": msg.id}

        return {"text": text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"STT error: {e}")


# ─────────────────────────────────────────────
# 15. AUTO-END INACTIVE SESSIONS
# Runs in a background thread every 2 minutes.
# Any session with no CCMessage and no AACLog in the last 10 minutes
# (and that started more than 10 minutes ago) is automatically closed.
# ─────────────────────────────────────────────

import time as _time

def _auto_end_inactive_sessions():
    while True:
        _time.sleep(120)  # check every 2 minutes
        try:
            db = SessionLocal()
            try:
                now    = dt.datetime.utcnow()
                active = db.query(ClassSession).filter_by(is_active=True).all()
                for sess in active:
                    # Find the most recent activity for this session
                    last_cc = (
                        db.query(CCMessage.sent_at)
                        .filter(CCMessage.session_id == sess.id)
                        .order_by(CCMessage.sent_at.desc())
                        .first()
                    )
                    last_aac = (
                        db.query(AACLog.tapped_at)
                        .filter(AACLog.session_id == sess.id)
                        .order_by(AACLog.tapped_at.desc())
                        .first()
                    )
                    last_join = (
                        db.query(SessionParticipant.joined_at)
                        .filter(SessionParticipant.session_id == sess.id)
                        .order_by(SessionParticipant.joined_at.desc())
                        .first()
                    )
                    # Use started_at as the baseline when there's no activity yet
                    candidates = [sess.started_at] if sess.started_at else []
                    if last_cc:   candidates.append(last_cc[0])
                    if last_aac:  candidates.append(last_aac[0])
                    if last_join: candidates.append(last_join[0])
                    if not candidates:
                        continue

                    last_activity = max(t for t in candidates if t)
                    try:
                        idle_seconds = (now - dt.datetime.fromisoformat(last_activity)).total_seconds()
                    except Exception:
                        continue

                    if idle_seconds >= 600:  # 10 minutes of idle
                        sess.is_active    = False
                        sess.ended_reason = "inactivity"
                        sess.ended_at     = dt.datetime.utcnow().isoformat()
                        print(
                            f"[auto-end] session {sess.id} (code={sess.session_code}) "
                            f"ended — idle {idle_seconds/60:.1f} min"
                        )
                db.commit()
            finally:
                db.close()
        except Exception as e:
            print(f"[auto-end] error: {e}")

_bg = threading.Thread(target=_auto_end_inactive_sessions, daemon=True)
_bg.start()