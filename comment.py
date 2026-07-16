import streamlit as st
import tensorflow as tf
import pandas as pd
import numpy as np
import pickle
import re

from tensorflow.keras.preprocessing.sequence import pad_sequences


st.set_page_config(
    page_title="Comment Toxicity Detection",
    page_icon="💬",
    layout="wide"
)

st.title("💬 Comment Toxicity Detection using Deep Learning")

st.markdown("""
This application predicts whether a comment belongs to one or more toxicity categories using a Deep Learning (LSTM) model.
""")

st.divider()

# --------------------------------------------------
# Load Model & Tokenizer
# --------------------------------------------------

model = tf.keras.models.load_model("comment_toxicity_model.keras")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

MAX_LENGTH = 200

labels = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate"
]

# --------------------------------------------------
# Text Cleaning Function
# --------------------------------------------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text

# --------------------------------------------------
# Prediction Function
# --------------------------------------------------

def predict_comment(comment):

    comment = clean_text(comment)

    sequence = tokenizer.texts_to_sequences([comment])

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LENGTH,
        padding="post",
        truncating="post"
    )

    prediction = model.predict(padded, verbose=0)[0]

    return prediction

# --------------------------------------------------
# Sidebar Navigation
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a Page",
    (
        "Home",
        "Bulk Prediction",
        "Model Performance",
    )
)

# ==================================================
# SINGLE PREDICTION
# ==================================================

# ==================================================
# HOME PAGE
# ==================================================

if page == "Home":

    st.header("Real-Time Comment Toxicity Prediction")

    st.subheader("Choose Input Method")

    input_method = st.radio(
        "Select one option",
        ("Type Your Own Comment", "Use Sample Comment")
    )

    if input_method == "Type Your Own Comment":

        comment = st.text_area(
            "Enter Comment",
            height=150
        )

        final_comment = comment

    else:

        sample_comments = [

            "I love this movie",

            "You are an idiot",

            "I will kill you",

            "You are stupid and useless",

            "Have a wonderful day"

        ]

        final_comment = st.selectbox(

            "Choose a Sample Comment",

            sample_comments

        )

    if st.button("Predict"):

        # If user typed a comment, use it.
        if comment.strip() != "":

            final_comment = comment

        # Otherwise use sample.
        elif selected_sample != "":

            final_comment = selected_sample

        else:

            st.warning("Please enter a comment or choose a sample.")

            st.stop()

        prediction = predict_comment(final_comment)

        st.success("Prediction Completed")

        result_df = pd.DataFrame({

            "Category": labels,

            "Probability": np.round(prediction,4),

            "Prediction":[

                "✅ Yes" if x>0.5 else "❌ No"

                for x in prediction

            ]

        })

        st.subheader("Prediction Results")

        st.dataframe(result_df)

# ==================================================
# BULK PREDICTION
# ==================================================

elif page == "Bulk Prediction":

    st.header("Bulk Prediction using CSV")

    uploaded_file = st.file_uploader(
        "Upload a CSV file containing 'comment_text' column",
        type=["csv"]
    )

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data")
        st.dataframe(df.head())

        if "comment_text" not in df.columns:

            st.error("CSV must contain a column named 'comment_text'.")

        else:

            clean_comments = df["comment_text"].apply(clean_text)

            sequences = tokenizer.texts_to_sequences(clean_comments)

            padded = pad_sequences(
                sequences,
                maxlen=MAX_LENGTH,
                padding="post",
                truncating="post"
            )

            predictions = model.predict(padded, verbose=0)

            prediction_df = pd.DataFrame(
                predictions,
                columns=labels
            )

            for col in labels:
                prediction_df[col] = (
                    prediction_df[col] > 0.5
                ).astype(int)

            final_df = pd.concat([df, prediction_df], axis=1)

            st.subheader("Prediction Results")

            st.dataframe(final_df)

            csv = final_df.to_csv(index=False)

            st.download_button(
                "Download Prediction CSV",
                csv,
                "CommentToxicity_predictions.csv",
                "text/csv"
            )    

# ==================================================
# MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.header("Model Performance")

    metrics = pd.DataFrame({

        "Metric":[
            "Training Accuracy",
            "Validation Accuracy",
            "Micro Precision",
            "Micro Recall",
            "Micro F1 Score",
            "Macro Precision",
            "Macro Recall",
            "Macro F1 Score"
        ],

        "Value":[
            "98.42 %",
            "99.39 %",
            "0.875",
            "0.742",
            "0.803",
            "0.743",
            "0.411",
            "0.434"
        ]

    })

    st.table(metrics)

    st.subheader("Project Summary")

    st.markdown("""
- Model Used : LSTM (Long Short-Term Memory)
- Embedding Dimension : 128
- Vocabulary Size : 50000
- Maximum Sequence Length : 200
- Optimizer : Adam
- Loss Function : Binary Crossentropy
- Epochs : 5
- Batch Size : 32
""")
    
