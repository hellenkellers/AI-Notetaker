import whisper
from google import genai
from dotenv import load_dotenv
import os

# Load API key
load_dotenv("key.env")
GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")

# Create client
client = genai.Client(api_key=GOOGLE_API_KEY)

# Load whisper model
whisper_model = whisper.load_model("turbo")

# Transcribe
print("Transcribing...")
result = whisper_model.transcribe("audio.mp3")
transcript = result["text"]
print("Done transcribing!")

# Summarize
def get_summary(transcript):
    prompt = """Summarize and take notes on the following transcript from a lecture:
    
    """ + transcript
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text

summary = get_summary(transcript)
print(summary)