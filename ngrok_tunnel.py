import sys
from pyngrok import ngrok

print("Starting ngrok tunnel for port 8501...")
# Note: To use ngrok, an auth token must be configured if this isn't a fresh environment, 
# but usually pyngrok provisions a random link automatically on a fresh environment.
try:
    public_url = ngrok.connect(8501)
    print(f"\\n SUCCESS! Your Streamlit app is live at:")
    print(f"\\n URL: {public_url.public_url}\\n")
except Exception as e:
    print(f"Failed to start ngrok tunnel: {e}")
