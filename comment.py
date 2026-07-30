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

    st.title("💬 Comment Toxicity Detection using Deep Learning")

    st.markdown("""
    This application predicts whether a comment belongs to one or more toxicity categories using an LSTM Deep Learning model.
    """)
    

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "🤖 Model",
        "LSTM"
    )

    col2.metric(
        "📝 Classes",
        "6"
    )

    col3.metric(
        "🎯 Validation Accuracy",
        "99.39%"
    )

    col4.metric(
        "📊 Micro F1",
        "0.803"
    )

    
    st.divider()

    comment = st.text_area(
        "Enter Comment",
        height=150,
        placeholder="Type a comment here..."
    )
       
    if st.button("Predict"):

        if comment.strip() == "":
            st.warning("Please enter a comment.")
            st.stop()

        clean = clean_text(comment)

        sequence = tokenizer.texts_to_sequences([clean])

        padded = pad_sequences(
            sequence,
            maxlen=MAX_LENGTH,
            padding="post",
            truncating="post"
        )

        prediction = model.predict(padded, verbose=0)[0]

        result_df = pd.DataFrame({
            "Category": labels,
            "Probability": prediction.round(4),
            "Prediction": (prediction > 0.5).astype(int)
        })

        # Predicted labels summary
        predicted_labels = [
            label.replace("_", " ").title()
            for label, pred in zip(labels, (prediction > 0.5).astype(int))
            if pred == 1
        ]

        st.subheader("Prediction Summary")

        if predicted_labels:
            st.success(
                "This comment is classified as: **" +
                ", ".join(predicted_labels) +
                "**"
            )
        else:
            st.success("✅ This comment is classified as **Non-Toxic**.")

        st.subheader("Prediction Results")

        st.dataframe(
            result_df,
            use_container_width=True
        )
    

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

            if st.button("Predict CSV"):
               with st.spinner("Predicting comments... Please wait."):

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
    st.info(
    "The model was evaluated using Accuracy, Precision, Recall, F1-Score and Confusion Matrix.")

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

    support = pd.DataFrame({

        "Class":[

            "Toxic",

            "Severe Toxic",

            "Obscene",

            "Threat",

            "Insult",

            "Identity Hate"

        ],

        "Support":[

            15294,

            1595,

            8449,

            478,

            7877,

            1405

        ]

    })

    st.subheader("Training Samples per Class")

    st.bar_chart(
        support.set_index("Class") )

    st.caption(
        "Threat and Identity Hate contain fewer training samples, resulting in lower prediction performance."

    )

    metrics_chart = pd.DataFrame({

        "Metric":[
            "Micro Precision",
            "Micro Recall",
            "Micro F1",
            "Macro Precision",
            "Macro Recall",
            "Macro F1"
        ],

        "Score":[
            0.875,
            0.742,
            0.803,
            0.743,
            0.411,
            0.434
        ]

    })
    st.subheader("Overall Metric Comparison")

    st.bar_chart(metrics_chart.set_index("Metric"))


    
    st.subheader("Training Accuracy")

    accuracy_df = pd.DataFrame({
        "Epoch": [1, 2, 3, 4, 5],
        "Training Accuracy": [0.9153, 0.9929, 0.9926, 0.9913, 0.9842],
        "Validation Accuracy": [0.9941, 0.9941, 0.9941, 0.9941, 0.9939]
    })

    st.dataframe(
        accuracy_df.style.format({
            "Training Accuracy": "{:.4f}",
            "Validation Accuracy": "{:.4f}"
        }),
        use_container_width=True
    )

    st.subheader("Training Loss")

    loss_df = pd.DataFrame({
        "Epoch": [1, 2, 3, 4, 5],
        "Training Loss": [0.1463, 0.0882, 0.0491, 0.0422, 0.0372],
        "Validation Loss": [0.1401, 0.0532, 0.0492, 0.0497, 0.0552]
    })

    st.dataframe(
        loss_df.style.format({
            "Training Loss": "{:.4f}",
            "Validation Loss": "{:.4f}"
        }),
        use_container_width=True
    )
            

    st.subheader("Model Configuration")

    st.markdown("""
    - Model Used : LSTM (Long Short-Term Memory)
    - Embedding Dimension : 128
    - Vocabulary Size : 50000
    - Maximum Sequence Length : 200
    - Activation Function : Sigmoid
    - Output Layer : 6 Neurons           
    - Optimizer : Adam
    - Loss Function : Binary Crossentropy
    - Epochs : 5
    - Batch Size : 32
    """)