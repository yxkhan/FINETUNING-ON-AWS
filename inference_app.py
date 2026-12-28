# Streamlit is used to create a web UI for the user to input prompts
import streamlit as st

# 'requests' allows your app to call an API Gateway endpoint using HTTP POST
import requests

# JSON module for encoding/decoding API request/response
import json

# OS + dotenv are used for reading environment variables
import os
from dotenv import load_dotenv

# Load environment variables from a .env file into Python
load_dotenv()

# Read API endpoint URL and API Key (if used) from environment variables
API_URL = os.getenv("API_URL")
print(API_URL)  # Debug print to confirm the API URL is loaded
API_KEY = os.getenv("API_KEY")  # Optional: only if your API Gateway uses an API key


# ---- Streamlit UI Setup ----

# Configure page title and layout
st.set_page_config(page_title="Inference App", layout="wide")

# Page heading
st.title("Inference Application")

# Text area for user to input a prompt
prompt = st.text_area("Enter your prompt:", height=200)


# ---- When USER CLICKS BUTTON ----

if st.button("Generate Response"):

    # 1. Guard condition: prevent empty input
    if not prompt or not prompt.strip():
        st.warning("Please enter a prompt before generating a response.")
        st.stop()  # Stops execution for this button click

    # 2. Call API Gateway inside a spinner animation
    with st.spinner("Calling LLM..."):
        try:
            # Payload structure expected by your Lambda/SageMaker endpoint
            payload = {"inputs": prompt}

            # Make the POST request
            # timeout=60 prevents the UI from hanging forever
            response = requests.post(API_URL, json=payload, timeout=60)

            # Try to parse JSON response from API Gateway
            try:
                raw_json = response.json()
            except Exception:
                # If JSON fails, show raw text
                raw_json = {"raw_text": response.text}

            # Show raw JSON for debugging (collapse by default)
            with st.expander("RAW JSON FROM API:", expanded=False):
                st.code(json.dumps(raw_json, indent=2, ensure_ascii=False))

            # 3. If HTTP status is not 200 → show error
            if response.status_code != 200:
                msg = raw_json.get("message", f"HTTP {response.status_code}")
                st.error(f"Error from API: {msg}")
                st.stop()

            # 4. Lambda Proxy format:
            #    Lambda returns: {"statusCode": 200, "body": "...json string..."}
            if "body" in raw_json:
                body_str = raw_json.get("body", "{}")

                # Parse the inner body (string → dict)
                try:
                    inner = json.loads(body_str)
                except json.JSONDecodeError:
                    st.error("Could not parse Lambda body JSON.")
                    st.code(body_str)
                    st.stop()
            else:
                # If Lambda didn't wrap response → use raw JSON directly
                inner = raw_json

            # 5. Extract result → could be:
            #    - list[{ "generated_text": ... }]
            #    - dict
            #    - string
            result = inner.get("result", [])

            # If result is a list → combine multiple generated texts
            if isinstance(result, list) and result:
                generated_texts = []
                for item in result:
                    if isinstance(item, dict):
                        generated_texts.append(item.get("generated_text", str(item)))
                    else:
                        generated_texts.append(str(item))

                # Join multiple outputs with spacing
                generated = "\n\n".join(generated_texts)

            # If result is a dict → pick generated_text
            elif isinstance(result, dict):
                generated = result.get("generated_text", str(result))

            # Else → treat result as string
            else:
                generated = str(result)

            # 6. Display final output on UI
            st.success("Response Received")
            st.subheader("LLM Answer")
            st.markdown(generated)

        # Catch network timeout
        except requests.Timeout:
            st.error("Request to API Gateway timed out. Try again or shorten the prompt.")

        # Catch all other unexpected errors
        except Exception as e:
            st.error("Something went wrong while calling the API.")
            st.exception(e)
