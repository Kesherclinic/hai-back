"""
Firebase Service — HAI Backend
Connects Python backend to Firebase Firestore + Firebase Storage
Handles: subjects, sessions, emotion_results, conclusions, session video uploads
"""

import firebase_admin
from firebase_admin import credentials, firestore, storage
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
import uuid
import os
import json
import csv
import io
import re
import random
import subprocess
import imageio_ffmpeg

# ── Firebase Storage bucket for this project ──
FIREBASE_STORAGE_BUCKET = "hai-app-2ebc3.firebasestorage.app"

# ── Initialize Firebase ──
_db = None

def get_db():
    global _db
    if _db is None:
        key_path = Path(__file__).parent.parent / "firebase_key.json"
        if not key_path.exists():
            raise FileNotFoundError(
                f"firebase_key.json not found at {key_path}\n"
                "Download it from Firebase Console → Project Settings → Service Accounts"
            )
        if not firebase_admin._apps:
            cred = credentials.Certificate(str(key_path))
            firebase_admin.initialize_app(cred, {
                "storageBucket": FIREBASE_STORAGE_BUCKET,
            })
        _db = firestore.client()
    return _db


# ══════════════════════════════════════════
# SUBJECTS — נבדקים
# ══════════════════════════════════════════

def create_subject(name: str, age: int = None, notes: str = "") -> str:
    """
    Create a new subject record.
    Returns the new subject_id.

    Schema:
    subjects/{subject_id}
        name:        str
        age:         int | None
        notes:       str
        created_at:  timestamp
    """
    db = get_db()
    ref = db.collection("subjects").document()
    ref.set({
        "name":       name,
        "age":        age,
        "notes":      notes,
        "created_at": datetime.utcnow(),
    })
    print(f"✅ Subject created: {ref.id} ({name})")
    return ref.id


def get_subject(subject_id: str) -> dict | None:
    db = get_db()
    doc = db.collection("subjects").document(subject_id).get()
    return doc.to_dict() if doc.exists else None


def list_subjects() -> list[dict]:
    db = get_db()
    docs = db.collection("subjects").order_by("created_at", direction=firestore.Query.DESCENDING).stream()
    return [{"id": d.id, **d.to_dict()} for d in docs]


# ══════════════════════════════════════════
# שלב 1 (תוכנית העבודה — אבטחה ופרטיות): זהות נבדקים אמיתית
# ══════════════════════════════════════════
# להבדיל מ-create_subject למעלה (שנועד לזרימה הישנה — נבדק אנונימי שממלא טופס
# ומקבל subject_id חדש כל פעם), הפונקציות כאן מניחות שה-subject_id הוא כבר
# ה-UID האמיתי שלו מ-Firebase Authentication (ראו auth_setup/bulk_create_subject_accounts.py).
# כלומר: subjects/{subject_id} וה-UID של המשתמש ב-Firebase Auth הם בדיוק אותו
# מזהה — אין טבלת מיפוי נפרדת.
#
# שדות חדשים ב-subjects/{uid}:
#   login_username:     str   — שם המשתמש הנוכחי להתחברות (החלק שלפני @hai-subjects.local
#                                בפסבדו-אימייל שנשלח ל-Firebase Auth). מתחיל כאחד מ-100
#                                השמות שהוכנו מראש, ומתחלף לשם שהנבדק בוחר באיפוס הראשון.
#   needs_reset:        bool  — True כל עוד הנבדק לא עשה את איפוס שם המשתמש+הסיסמא
#                                הראשוני (נכון רק לחשבונות שהוכנו מראש).
#   profile_completed:  bool  — True מרגע שטופס הפרטים האישיים (שם/גיל/מגדר/מייל) מולא
#                                בפעם הראשונה. ברגע ש-True, בכניסות הבאות לא מציגים את
#                                הטופס הזה שוב — רק מסך אישור "זהו הסשן השני/שלישי".
#   session_count:      int   — כמות הסשנים שהווידאו שלהם נשמר בהצלחה. זה מה שקובע אם
#                                זו הכניסה הראשונה (0) או סשן חוזר (1,2,...), ואיזה מספר
#                                סשן להציג במסך האישור.
#   role:               str   — "subject", משוכפל מה-custom claim בפיירבייס (לנוחות
#                                תצוגה/שאילתות באדמין; לא משמש לבדיקת הרשאות בבקאנד —
#                                לכך משמש ה-custom claim האמיתי בטוקן, ראו main.py).
#
# שדות קיימים (name/age/gender/notes) ממשיכים להתמלא רק דרך טופס הפרטים
# האישיים (IntakePage/PersonalDetailsPage), ושם התיקייה בסטוראג' (ראו
# get_subject_folder_name למעלה) ממשיך להיגזר מ-name בדיוק כמו היום — איפוס
# שם המשתמש להתחברות לא נוגע בשם הזה בכלל.

def create_provisioned_subject(uid: str, login_username: str) -> None:
    """
    נקרא רק מהסקריפט החד-פעמי שמכין את 100 חשבונות הנבדקים מראש
    (auth_setup/bulk_create_subject_accounts.py). יוצר את מסמך ה-Firestore
    התואם לחשבון Firebase Auth שכבר נוצר עם אותו uid בדיוק.
    """
    db = get_db()
    db.collection("subjects").document(uid).set({
        "name":              None,
        "age":               None,
        "gender":            None,
        "notes":             "",
        "created_at":        datetime.utcnow(),
        "login_username":    login_username,
        "needs_reset":       True,
        "profile_completed": False,
        "session_count":     0,
        "role":              "subject",
    })


def update_login_credentials(uid: str, new_username: str) -> None:
    """
    נקרא מ-POST /auth/reset ב-main.py, אחרי שהסיסמא כבר עודכנה בפיירבייס
    אוטנטיקיישן עצמו (auth.update_user) ושם המשתמש החדש אומת כפנוי. מסמן
    שהאיפוס ההתחלתי בוצע, כדי שבכניסה הבאה לא יוצג מסך האיפוס הזה שוב.
    """
    db = get_db()
    db.collection("subjects").document(uid).update({
        "login_username": new_username,
        "needs_reset":     False,
    })


def complete_subject_profile(uid: str, name: str, age: int = None,
                              gender: str = None, notes: str = "") -> None:
    """
    נקרא מ-POST /subjects/me/profile, בפעם הראשונה בלבד (לפני שה-flag
    profile_completed עולה ל-True). זהו המקום היחיד ששם הנבדק נקבע — ושם
    התיקייה בסטוראג' (get_subject_folder_name) ממשיך להסתמך על אותו name.
    """
    db = get_db()
    db.collection("subjects").document(uid).update({
        "name":              name,
        "age":               age,
        "gender":            gender,
        "notes":             notes,
        "profile_completed": True,
    })


def increment_session_count(subject_id: str) -> int:
    """
    נקרא מ-main.py מיד אחרי שהווידאו של סשן נשמר בהצלחה (status="recorded").
    זה המונה שקובע אם הכניסה הבאה של הנבדק תוצג כ"סשן שני/שלישי" (מסך אישור)
    או כטופס פרטים אישיים (אם זו עדיין הכניסה הראשונה). מחזיר את המונה החדש.
    """
    db = get_db()
    ref = db.collection("subjects").document(subject_id)
    ref.update({"session_count": firestore.Increment(1)})
    return ref.get().to_dict().get("session_count", 0)


# ══════════════════════════════════════════
# שלב 14 (תוכנית העבודה — אבטחה ופרטיות): שיבוץ תמונות-גירוי פר-נבדק
# ══════════════════════════════════════════
# לכל אחד מ-8 תחומי החיים (ראו DOMAIN_IDS למטה — חייב להישאר זהה בדיוק לרשימת
# ה-DOMAINS ב-TestPage.js בפרונט, כולל סדר האותיות של כל id) יש כעת 6 תמונות
# גירוי, לא 2: domain_1 עד domain_3 ("קבוצה א'" — שלוש גרסאות-סגנון דומות
# אחת לשנייה) ו-domain_4 עד domain_6 ("קבוצה ב'" — שלוש גרסאות נוספות). לפי
# בקשת ניקו:
#   1. בכל אחד משלושת הסשנים של נבדק נתון, בכל תחום, הוא נחשף לתמונה אחת
#      מקבוצה א' ותמונה אחת מקבוצה ב' — לעולם לא שתיים מאותה קבוצה.
#   2. לאורך שלושת הסשנים, כל 6 התמונות מוצגות — פעם אחת כל אחת, בלי חזרות.
#   3. השיבוץ הזה חייב להיות אקראי אמיתי (לא מחושב-מחדש/pseudo-random לפי
#      ה-uid), ולהישאר עקבי בין הסשנים של אותו נבדק — ולכן הוא נוצר פעם אחת
#      (בפעם הראשונה שהוא נדרש) ונשמר על מסמך הנבדק עצמו, לא מחושב-מחדש בכל
#      קריאה.
# (איזו מהתמונות בזוג מוצגת ראשונה בתוך השלב עצמו — "תמונה 1" מול "תמונה 2"
# — מוגרלת בנפרד, טרייה בכל סשן, בצד הפרונט (TestPage.js): זה לא משפיע על
# זהות התמונות שמוצגות, רק על הסדר שלהן, ולכן אין צורך לשמור את זה כאן.)
#
# שדה חדש ב-subjects/{uid}:
#   image_assignment: dict  — {domain_id: {"group_a_order": [int,int,int],
#                                           "group_b_order": [int,int,int]}}
#   כאשר group_a_order[i]/group_b_order[i] הם מספרי התמונות (1-3 / 4-6
#   בהתאמה) שיוצגו לנבדק הזה בסשן מספר i (0-indexed, תואם session_count
#   כפי שהוא לפני הסשן הנוכחי — ראו GET /auth/me).
DOMAIN_IDS = ["art", "sport", "nature", "tech", "care", "culture", "knowledge", "spirituality"]


def _generate_image_assignment() -> dict:
    """בונה שיבוץ אקראי אמיתי אחד — שתי הגרלות (קבוצה א', קבוצה ב') לכל תחום."""
    assignment = {}
    for domain_id in DOMAIN_IDS:
        group_a = [1, 2, 3]
        group_b = [4, 5, 6]
        random.shuffle(group_a)
        random.shuffle(group_b)
        assignment[domain_id] = {"group_a_order": group_a, "group_b_order": group_b}
    return assignment


def get_or_create_image_assignment(subject_id: str) -> dict:
    """
    נקרא מ-GET /auth/me. אם לנבדק כבר יש שיבוץ שמור — מחזיר אותו כמו שהוא
    (בלי ליצור מחדש, כדי לא "לשבור" שיבוץ שכבר התחיל להיחשף אליו בסשן קודם).
    אם אין (נבדק חדש, או נבדק ישן מלפני השינוי הזה) — מגריל שיבוץ חדש, שומר
    אותו על מסמך הנבדק, ומחזיר אותו.

    הערה: אין כאן נעילה/טרנזקציה מול קריאה כפולה בו-זמנית בדיוק (אותו נבדק
    שמתחבר משני מכשירים באותה שנייה ממש, לפני שהשיבוץ הראשון נשמר) — זה
    תרחיש נדיר מאוד בהקשר הזה, ולא נשמר אחריו כרגע.
    """
    db = get_db()
    ref = db.collection("subjects").document(subject_id)
    subject = ref.get().to_dict() or {}
    existing = subject.get("image_assignment")
    if existing:
        return existing
    assignment = _generate_image_assignment()
    ref.update({"image_assignment": assignment})
    return assignment


# ══════════════════════════════════════════
# שלב 4 (תוכנית העבודה — אבטחה ופרטיות): תיעוד הסכמה מדעת
# ══════════════════════════════════════════
# לפני התיקון הזה, SubjectTosPage.js (מסך "תנאי שימוש והסכמה מדעת") היה רק
# UI — תיבת סימון שחוסמת את כפתור ההמשך, בלי שום רשומה שנשמרת בשום מקום. זה
# אומר שלא היה שום תיעוד, בדיעבד, שנבדק מסוים באמת הסכים ומתי. collection
# נפרד (לא שדה בודד על מסמך ה-subject) כדי שתהיה לנו רשומה-לכל-אירוע: המסך
# הזה מוצג בכל התחברות (גם ראשונה וגם חוזרת — ראו ההערה ב-SubjectTosPage.js),
# ולכן כל הסכמה היא אירוע בפני עצמו, לא רק "דגל" שמתעדכן. policy_version
# מאפשר בעתיד לדעת בדיוק לאיזה נוסח של התנאים הנבדק הסכים, גם אם הנוסח
# המשפטי הסופי (שלב 4, עדיין לא נכתב) יוחלף בהמשך.
def save_consent(subject_id: str, policy_version: str = "1.0") -> str:
    db = get_db()
    doc_ref = db.collection("consents").document()
    doc_ref.set({
        "subject_id":      subject_id,
        "policy_version":  policy_version,
        "agreed_at":       datetime.utcnow(),
    })
    return doc_ref.id


def list_consents(subject_id: str = None) -> list[dict]:
    """
    רשימת כל רשומות ההסכמה (או רק של נבדק ספציפי) — לשימוש עתידי אם תצטרך
    להראות הוכחת הסכמה (למשל לרשות מפקחת, או לנבדק שמבקש לדעת מה אישר).
    """
    db = get_db()
    q = db.collection("consents").order_by("agreed_at", direction=firestore.Query.DESCENDING)
    if subject_id:
        q = q.where("subject_id", "==", subject_id)
    return [{"id": d.id, **d.to_dict()} for d in q.stream()]


# ══════════════════════════════════════════
# SESSIONS — סשני בדיקה
# ══════════════════════════════════════════

def create_session(subject_id: str, protocol_version: str = "1.0") -> str:
    """
    Create a new test session for a subject.
    Returns the new session_id.

    Schema:
    sessions/{session_id}
        subject_id:        str
        protocol_version:  str
        status:            "pending" | "recording" | "processing" | "complete" | "error"
        video_path:        str | None      ← Firebase Storage download URL (or local path on failure)
        created_at:        timestamp
        completed_at:      timestamp | None
        error:             str | None
    """
    db = get_db()
    ref = db.collection("sessions").document()
    ref.set({
        "subject_id":       subject_id,
        "protocol_version": protocol_version,
        "status":           "pending",
        "video_path":       None,
        "created_at":       datetime.utcnow(),
        "completed_at":     None,
        "error":            None,
    })
    print(f"✅ Session created: {ref.id}")
    return ref.id


def update_session_status(session_id: str, status: str, **kwargs):
    """Update session status and any extra fields."""
    db = get_db()
    data = {"status": status, **kwargs}
    if status == "complete":
        data["completed_at"] = datetime.utcnow()
    db.collection("sessions").document(session_id).update(data)


def get_session(session_id: str) -> dict | None:
    db = get_db()
    doc = db.collection("sessions").document(session_id).get()
    return {"id": doc.id, **doc.to_dict()} if doc.exists else None


def list_sessions(subject_id: str = None) -> list[dict]:
    db = get_db()
    q = db.collection("sessions").order_by("created_at", direction=firestore.Query.DESCENDING)
    if subject_id:
        q = q.where("subject_id", "==", subject_id)
    return [{"id": d.id, **d.to_dict()} for d in q.stream()]


# ══════════════════════════════════════════
# SESSION VIDEO — הקלטת הנבדק (Firebase Storage)
# ══════════════════════════════════════════

def _subject_folder_name(subject_id: str, subject_name: str = None) -> str:
    """
    Builds a readable-but-unique Firebase Storage folder name for a subject:
    the subject's name (sanitized) plus a short suffix taken from their
    subject_id — e.g. "דוד כהן_a3f91c" — so two subjects who happen to share
    the same name (e.g. two people both named "דוד") still get separate
    folders and their recordings never get mixed into one place. Falls back
    to the bare subject_id if the subject has no name on file.
    """
    short_id = (subject_id or "")[:6] or "000000"
    name = (subject_name or "").strip()
    # מסירים תווים שעלולים ליצור תת-תיקיות לא מכוונות (/) או לשבור את הנתיב
    name = re.sub(r"[\/\\\x00-\x1f]", "", name)
    name = re.sub(r"\s+", " ", name).strip()
    name = name[:40]  # מגבילים אורך כדי לא ליצור נתיבים ארוכים מדי בסטוראג'
    if not name:
        return subject_id
    return f"{name}_{short_id}"


def get_subject_folder_name(subject_id: str) -> str:
    """Looks up the subject's name and returns their Storage folder name."""
    subject = get_subject(subject_id)
    name = subject.get("name") if subject else None
    return _subject_folder_name(subject_id, name)


def _convert_webm_to_mp4(webm_path: Path) -> Path:
    """
    שלב 6 (תוכנית העבודה — אבטחה ופרטיות): ממיר קובץ .webm (כך שהדפדפן
    מקליט, VP8/VP9+Opus) ל-.mp4 תקני (H.264+AAC) — מקומית, על השרת עצמו,
    בלי להעלות שום דבר לשום אתר/שירות המרה חיצוני. ffmpeg מגיע כבר ארוז
    בתוך חבילת imageio-ffmpeg (בינארי שהותקן יחד עם pip install), כך
    שאין צורך להתקין שום דבר נוסף ברמת מערכת ההפעלה של Render.

    מחזיר את הנתיב לקובץ ה-mp4 החדש. זורק חריגה אם ההמרה נכשלת (הקורא
    אחראי לתפוס את זה וליפול בחזרה לקובץ ה-webm המקורי — ראו
    upload_session_video למטה).
    """
    # שלב 10 (תוכנית העבודה — אבטחה ופרטיות): "ultrafast" במקום "veryfast" —
    # קובץ פלט קצת יותר גדול, אבל קידוד מהיר יותר בפועל על ה-CPU המוגבל של
    # Render, שמקצר את זמן ההמתנה הכולל של הנבדק.
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    mp4_path = webm_path.with_suffix(".mp4")
    cmd = [
        ffmpeg_exe,
        "-y",                         # דריסת קובץ פלט קודם אם קיים
        "-i", str(webm_path),
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-c:a", "aac",
        "-movflags", "+faststart",    # מאפשר התחלת נגינה לפני שההורדה נגמרת
        str(mp4_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not mp4_path.exists():
        raise RuntimeError(f"ffmpeg נכשל (קוד {result.returncode}): {result.stderr[-2000:]}")
    return mp4_path


def upload_session_video(subject_id: str, session_id: str, local_path: Path, kind: str = "camera", convert: bool = True) -> str:
    """
    Uploads a subject's recorded session video (local .webm file, currently
    sitting on Render's ephemeral disk) to Firebase Storage, so it survives
    server restarts/redeploys and is reachable by Nico at any time.

    שלב 6: לפני ההעלאה, הקובץ מומר מ-webm ל-mp4 מקומית (ראו
    _convert_webm_to_mp4 למעלה) — כדי שלא יהיה צורך להעלות הקלטות רגישות
    של נבדקים לשום אתר המרה חיצוני כדי לקבל mp4 אמיתי. אם ההמרה נכשלת
    מסיבה כלשהי (מקרה חריג), נופלים בחזרה להעלאת ה-webm המקורי כגיבוי —
    כדי שלא לאבד את ההקלטה בשום מקרה — והשגיאה מתועדת בלוג.

    הקובץ המועלה גם מסומן Content-Disposition: attachment, כך שפתיחת
    הקישור (דרך generate_signed_video_url) גורמת להורדה ממשית של קובץ
    mp4, במקום נגינה "זורמת" בתוך הדפדפן.

    שלב 8 (תוכנית העבודה — אבטחה ופרטיות): אותה פונקציה בדיוק משמשת גם
    להעלאת הקלטת המסך של הנבדק (ראו TestPage.js) — kind="screen" — לצד
    הקלטת המצלמה הרגילה (kind="camera", ברירת המחדל). ה-kind קובע רק את
    שם הקובץ בסטוראג' (סיומת "_screen" לפני ההרחבה), כדי שהשתיים לא ידרסו
    זו את זו באותה תיקיית נבדק.

    שלב 10: convert=False מדלג על ההמרה ל-mp4 כליל ומעלה את ה-webm כמו
    שהוא — נשאר כאופציה כאן (לא בשימוש כרגע, גם הקלטת המסך הופכת ל-mp4
    בסוף, לפי העדפת ניקו), למקרה שיהיה רצוי בעתיד לחסוך את זמן ה-CPU
    של ההמרה על חשבון קבלת webm במקום mp4.

    Stored at: recordings/{subject name + short id}/{session_id}.mp4 (camera)
    or recordings/{subject name + short id}/{session_id}_screen.mp4 (screen) —
    grouped in a per-subject folder, alongside that same session's timeline
    CSV (see upload_session_timeline below).
    Returns the Storage path (not a public URL — אין יותר טוקן גישה
    ציבורי קבוע; צפייה/הורדה בפועל עוברת תמיד דרך generate_signed_video_url,
    שדורשת אימות+בעלות קודם).

    NOTE: sessions recorded before this change are still sitting at the old
    .webm path — generate_signed_video_url למטה יודעת למצוא גם אותן.
    """
    get_db()  # ensures firebase_admin app (with storageBucket) is initialized

    folder = get_subject_folder_name(subject_id)
    suffix = "" if kind == "camera" else f"_{kind}"

    if not convert:
        upload_path = local_path
        storage_path = f"recordings/{folder}/{session_id}{suffix}.webm"
        content_type = "video/webm"
    else:
        try:
            upload_path = _convert_webm_to_mp4(local_path)
            storage_path = f"recordings/{folder}/{session_id}{suffix}.mp4"
            content_type = "video/mp4"
        except Exception as e:
            print(f"⚠️ המרת mp4 נכשלה, נופל בחזרה להעלאת ה-webm המקורי: {e}")
            upload_path = local_path
            storage_path = f"recordings/{folder}/{session_id}{suffix}.webm"
            content_type = "video/webm"

    bucket = storage.bucket()
    blob = bucket.blob(storage_path)
    blob.upload_from_filename(str(upload_path), content_type=content_type)
    blob.content_disposition = f'attachment; filename="{session_id}{suffix}.{storage_path.rsplit(".", 1)[-1]}"'
    blob.patch()

    # מנקים את קובץ ה-mp4 הזמני שנוצר (לא את ה-local_path המקורי — על זה
    # אחראי הקוד שקרא לפונקציה הזו, ב-main.py).
    if upload_path != local_path:
        upload_path.unlink(missing_ok=True)

    print(f"✅ Session video uploaded to Firebase Storage: {storage_path}")
    return storage_path


def generate_signed_video_url(subject_id: str, session_id: str, expires_minutes: int = 10, kind: str = "camera") -> str | None:
    """
    שלב 0 (תוכנית העבודה — אבטחה ופרטיות): קישור הורדה זמני לסרטון, שפג תוקפו
    אחרי expires_minutes דקות ונוצר רק דרך קריאה מאומתת לבקאנד (ראו
    /recordings/{session_id}/video ב-main.py) — במקום טוקן ציבורי קבוע.

    שלב 6: מנסה קודם למצוא גרסת mp4 (הפורמט הנוכחי, מאז שהוספנו המרה
    אוטומטית). אם היא לא קיימת, נופל בחזרה לחיפוש webm — זה מכסה גם
    סשנים ישנים שנשמרו לפני השינוי הזה, וגם את המקרה החריג שבו ההמרה
    נכשלה לסשן מסוים ונשמר רק webm. מחזיר None אם שום קובץ לא נמצא.

    שלב 8: kind="screen" מחזיר קישור להקלטת המסך הנפרדת של אותו סשן, במקום
    הקלטת המצלמה (kind="camera", ברירת המחדל) — ראו upload_session_video.
    כרגע אין עדיין נתיב/כפתור באדמין שמשתמש ב-kind="screen" (הוחלט להשתמש
    בינתיים בגישה ישירה דרך Firebase Storage כשצריך) — אבל האפשרות כאן
    מוכנה לכשתרצה להוסיף קישור הורדה גם לזה.
    """
    get_db()
    folder = get_subject_folder_name(subject_id)
    bucket = storage.bucket()
    suffix = "" if kind == "camera" else f"_{kind}"

    from datetime import timedelta
    for ext in ("mp4", "webm"):
        storage_path = f"recordings/{folder}/{session_id}{suffix}.{ext}"
        blob = bucket.blob(storage_path)
        if blob.exists():
            return blob.generate_signed_url(expiration=timedelta(minutes=expires_minutes), version="v4")
    return None


def _expand_timeline_to_csv(timeline_json: str) -> str:
    """
    Takes the raw segment log sent from the frontend (one row per phase/step
    the subject was in, each with start_sec/end_sec relative to the start of
    the recording) and expands it into a per-second table: one CSV row for
    every whole second of the recording, showing exactly what the subject was
    exposed to at that second. This makes it trivial to line this table up
    later against any other per-second signal (e.g. frame-by-frame emotion
    scores), instead of having to look up which segment a given second falls
    into by hand.
    """
    segments = json.loads(timeline_json) if timeline_json else []
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["second", "phase", "domain", "domain_label_he", "step", "step_label_he", "sub_phase", "label_he"])
    for seg in segments:
        start = seg.get("start_sec")
        if start is None:
            continue
        end = seg.get("end_sec")
        if end is None:
            end = start  # הקטע האחרון, אם משום מה לא נסגר כראוי — שורה אחת בלבד
        first_sec = int(start)
        last_sec = max(first_sec, int(end))
        for sec in range(first_sec, last_sec + 1):
            writer.writerow([
                sec,
                seg.get("phase", ""),
                seg.get("domain", "") or "",
                seg.get("domain_label_he", "") or "",
                seg.get("step", "") or "",
                seg.get("step_label_he", "") or "",
                seg.get("sub_phase", "") if seg.get("sub_phase") is not None else "",
                seg.get("label_he", "") or "",
            ])
    # BOM בתחילת הקובץ — כדי שגם תוכנות שלא מסתכלות על כותרת ה-Content-Type
    # (כמו Excel בפתיחת קובץ שהורד מקומית) יזהו נכון שהקובץ ב-UTF-8 ויציגו
    # את העברית נכון, במקום לנחש קידוד אחר ולהציג ג'יבריש.
    return "﻿" + output.getvalue()


def upload_session_timeline(subject_id: str, session_id: str, timeline_json: str) -> str:
    """
    Expands the frontend's timeline log (what the subject was exposed to,
    and when) into a per-second CSV table, and uploads it to Firebase
    Storage in the same per-subject folder as that session's video — so
    Nico can open both together and know exactly what was on screen/in the
    subject's ears at any given second of the recording.

    Stored at: recordings/{subject name + short id}/{session_id}_timeline.csv
    """
    get_db()
    csv_content = _expand_timeline_to_csv(timeline_json)

    folder = get_subject_folder_name(subject_id)
    storage_path = f"recordings/{folder}/{session_id}_timeline.csv"
    bucket = storage.bucket()
    blob = bucket.blob(storage_path)
    # charset=utf-8 מפורש — בלעדיו, דפדפן שפותח את הלינק ישירות מנחש קידוד
    # (לרוב Latin-1/Windows-1252) ומציג את העברית כג'יבריש, למרות שהבתים
    # בקובץ עצמו תקינים ב-UTF-8.
    blob.upload_from_string(csv_content, content_type="text/csv; charset=utf-8")

    token = str(uuid.uuid4())
    blob.metadata = {"firebaseStorageDownloadTokens": token}
    # Content-Disposition: attachment — בלעדיו, הדפדפן מציג את הקובץ כטקסט
    # בתוך הטאב כשנכנסים ללינק; עם זה, הוא יורד/נשמר ישירות כקובץ .csv בעל
    # שם קריא, מוכן לפתיחה ב-Excel/Numbers כטבלה מסודרת.
    blob.content_disposition = f'attachment; filename="{session_id}_timeline.csv"'
    blob.patch()

    download_url = (
        f"https://firebasestorage.googleapis.com/v0/b/{FIREBASE_STORAGE_BUCKET}"
        f"/o/{quote(storage_path, safe='')}?alt=media&token={token}"
    )
    print(f"✅ Session timeline uploaded to Firebase Storage: {storage_path}")
    return download_url


def generate_signed_timeline_url(subject_id: str, session_id: str, expires_minutes: int = 10) -> str | None:
    """
    שלב 0 — מקביל ל-generate_signed_video_url, עבור קובץ ה-CSV של ציר הזמן.
    מחזיר None אם הקובץ לא קיים בסטוראג'.
    """
    get_db()
    folder = get_subject_folder_name(subject_id)
    storage_path = f"recordings/{folder}/{session_id}_timeline.csv"
    bucket = storage.bucket()
    blob = bucket.blob(storage_path)
    if not blob.exists():
        return None
    from datetime import timedelta
    return blob.generate_signed_url(expiration=timedelta(minutes=expires_minutes), version="v4")


# ══════════════════════════════════════════
# EMOTION RESULTS — תוצאות רגשיות
# ══════════════════════════════════════════

def save_emotion_results(session_id: str, video_stats: dict, audio_stats: dict,
                          peaks: dict, domain_scores: list, rejection_flags: list):
    """
    Save full emotion analysis results for a session.

    Schema:
    emotion_results/{session_id}
        session_id:      str
        video_stats:     dict   ← mean valence/arousal, max Z, dominant emotion
        audio_stats:     dict   ← same for audio channel
        peaks:           dict   ← {video: [...], audio: [...]}
        domain_scores:   list   ← [{domain_id, hai_score, peak_z, ...}, ...]
        top_domains:     list   ← top 3 domains with Z > 1.5
        signature_peaks: list   ← peaks with Z > 2.0 and duration > 5s
        rejection_flags: list   ← moments of strong negative affinity
        saved_at:        timestamp
    """
    db = get_db()
    top_domains = sorted(
        [d for d in domain_scores if d.get("classification") in ("strong", "notable")],
        key=lambda x: x.get("hai_score", 0), reverse=True
    )[:3]

    signature_peaks = [
        p for p in (peaks.get("video", []) + peaks.get("audio", []))
        if p.get("is_signature")
    ]

    db.collection("emotion_results").document(session_id).set({
        "session_id":      session_id,
        "video_stats":     video_stats,
        "audio_stats":     audio_stats,
        "peaks":           peaks,
        "domain_scores":   domain_scores,
        "top_domains":     top_domains,
        "signature_peaks": signature_peaks,
        "rejection_flags": rejection_flags,
        "saved_at":        datetime.utcnow(),
    })
    print(f"✅ Emotion results saved for session: {session_id}")


def get_emotion_results(session_id: str) -> dict | None:
    db = get_db()
    doc = db.collection("emotion_results").document(session_id).get()
    return doc.to_dict() if doc.exists else None


# ══════════════════════════════════════════
# CONCLUSIONS — מסקנות
# ══════════════════════════════════════════

def save_conclusion(session_id: str, subject_id: str,
                    top_domains: list, hai_scores: dict,
                    narrative: str, protocol_version: str = "1.0"):
    """
    Save the final HAI conclusion for a session.

    Schema:
    conclusions/{session_id}
        session_id:        str
        subject_id:        str
        protocol_version:  str
        top_domains:       list   ← [{rank, domain, label_he, hai_score, classification}]
        hai_scores:        dict   ← {domain_id: score} for all 8 domains
        narrative:         str    ← Claude-generated Hebrew narrative
        generated_at:      timestamp
    """
    db = get_db()
    db.collection("conclusions").document(session_id).set({
        "session_id":       session_id,
        "subject_id":       subject_id,
        "protocol_version": protocol_version,
        "top_domains":      top_domains,
        "hai_scores":       hai_scores,
        "narrative":        narrative,
        "generated_at":     datetime.utcnow(),
    })
    print(f"✅ Conclusion saved for session: {session_id}")


def get_conclusion(session_id: str) -> dict | None:
    db = get_db()
    doc = db.collection("conclusions").document(session_id).get()
    return doc.to_dict() if doc.exists else None


def list_conclusions(subject_id: str = None) -> list[dict]:
    db = get_db()
    q = db.collection("conclusions").order_by("generated_at", direction=firestore.Query.DESCENDING)
    if subject_id:
        q = q.where("subject_id", "==", subject_id)
    return [{"id": d.id, **d.to_dict()} for d in q.stream()]


# ══════════════════════════════════════════
# FULL PIPELINE SAVE
# ══════════════════════════════════════════

def save_full_session_results(session_id: str, subject_id: str, affinity_results: dict, narrative: str):
    """
    Convenience function: saves emotion_results + conclusion + updates session status.
    Called at the end of the full analysis pipeline.
    """
    # 1. Save emotion results
    save_emotion_results(
        session_id=session_id,
        video_stats=affinity_results.get("video", {}),
        audio_stats=affinity_results.get("audio", {}),
        peaks=affinity_results.get("peaks", {}),
        domain_scores=affinity_results.get("domain_scores", []),
        rejection_flags=affinity_results.get("rejection_flags", []),
    )

    # 2. Save conclusion
    top_domains = affinity_results.get("top_domains", [])
    hai_scores  = {
        d["domain_id"]: d["hai_score"]
        for d in affinity_results.get("domain_scores", [])
    }
    save_conclusion(
        session_id=session_id,
        subject_id=subject_id,
        top_domains=top_domains,
        hai_scores=hai_scores,
        narrative=narrative,
    )

    # 3. Mark session complete
    update_session_status(session_id, "complete")
    print(f"✅ Full session saved: {session_id}")
