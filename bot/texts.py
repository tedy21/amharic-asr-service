"""Everything the bot says. Plain text (no Markdown), so nothing needs escaping."""

WELCOME = (
    "Hello! I turn Amharic voice notes into text.\n\n"
    "Before I process any audio, please read the Terms of Use and the Privacy Policy, "
    "then tap “I accept”."
)

TERMS = (
    "Terms of Use\n\n"
    "1. Send only your own voice, or voices of people who agreed to be recorded.\n"
    "2. Do not send personal or financial information, such as ID, card or account "
    "numbers or passwords.\n"
    "3. Transcripts are produced automatically and can contain mistakes. Do not rely on "
    "them for medical, legal or financial decisions.\n"
    "4. Limits: up to 5 minutes per voice note, 10 voice notes per hour.\n"
    "5. This is a learning project, offered as is, with no guarantee of availability."
)

PRIVACY = (
    "Privacy Policy\n\n"
    "What the bot stores: your Telegram user ID, the time you accepted these terms, and "
    "the IDs of your transcription jobs. Not your name, username or phone number.\n\n"
    "Your audio is deleted as soon as it is transcribed, and within 24 hours at most. "
    "Transcripts are deleted from the server after 24 hours.\n\n"
    "Your audio is not kept to train the model. If that ever changes, you will be asked "
    "separately, and nothing changes unless you opt in.\n\n"
    "Logs never contain your audio or your transcripts.\n\n"
    "Send /deleteme at any time to delete everything stored about you. To keep the hourly "
    "limit fair, the bot still remembers the times of your voice notes from the last hour, "
    "in memory only, until that hour has passed."
)

BUTTON_TERMS = "Terms of Use"
BUTTON_PRIVACY = "Privacy Policy"
BUTTON_ACCEPT = "I accept"

ACCEPTED = "Thank you. Send me a voice note in Amharic and I will reply with the text."
ALREADY_ACCEPTED = "You are all set. Send me a voice note in Amharic."
NEEDS_CONSENT = "Please accept the terms first. I have not processed your audio."

# --- Transcription -------------------------------------------------------------------

QUEUED = "Got it. Waiting for a free worker…"
RUNNING = "Transcribing…"
NO_SPEECH = "I could not hear any speech in this voice note."
TOO_LONG = "This voice note is longer than {minutes} minutes. Please send a shorter one."
TOO_LARGE = "This file is too large for me to download. Please send a shorter voice note."
UNREADABLE = "I could not read this audio. Please record it again as a voice note."
BUSY = "I am busy right now. Please try again in a minute."
UNAVAILABLE = "The transcription service is not available right now. Please try again later."
FAILED = "Sorry, transcription failed. Please try again."
TIMED_OUT = "This is taking too long. Please try again later."
RATE_LIMITED = (
    "You have sent {limit} voice notes in the last hour. Please try again in {minutes} minute(s)."
)
STOPPED = "Your data was deleted, so I stopped this transcription."

# --- Help ----------------------------------------------------------------------------

HELP = (
    "Send me a voice note in Amharic and I will reply with the text. The text appears "
    "while I work and is complete when the “…” at the end disappears.\n\n"
    "Limits: up to {minutes} minutes per voice note, {limit} voice notes per hour.\n\n"
    "Commands:\n"
    "/start: terms of use and privacy policy\n"
    "/help: this message\n"
    "/deleteme: delete everything stored about you"
)

# --- /deleteme -----------------------------------------------------------------------

DELETE_CONFIRM = (
    "This deletes your transcripts on the server and everything the bot stores about you. "
    "You would need to accept the terms again to use the bot. Delete everything?"
)
BUTTON_DELETE = "Yes, delete everything"
BUTTON_KEEP = "Cancel"
NOTHING_STORED = "I have nothing stored about you."
DELETING = "Deleting…"
DELETED = "Done. Everything about you is deleted. Send /start if you want to use the bot again."
DELETE_KEPT = "Nothing was deleted."
DELETE_FAILED = (
    "I could not delete everything because the server is not reachable. Nothing is lost: "
    "please send /deleteme again later."
)
