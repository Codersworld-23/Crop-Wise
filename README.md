# CropWise

A data analytics and visualisation project along with the usage of ml and ai

live app : 
https://crop-wise-klukrseu4vwfuwtyzj9fs7.streamlit.app/

## Groq treatment advisory

Set `GROQ_API_KEY` in Streamlit Community Cloud under **App settings → Secrets**. For local runs, set `GROQ_API_KEY` in `.env`. The app reads Streamlit Secrets first and falls back to the environment. If Groq returns `401`, replace the rejected key in the relevant configuration and restart/redeploy; never commit or share the key.

The default model is `openai/gpt-oss-20b`, which Groq currently lists for its Developer plan. Optionally set `GROQ_MODEL` in Streamlit Secrets or `.env` to override it. If that model is unavailable, the app retries once with the default.
