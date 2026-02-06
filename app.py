import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import io

# Load the pre-trained Keras model
@st.cache_resource
def load_keras_model():
    model = tf.keras.models.load_model('mnist_cnn_model.keras')
    return model

model = load_keras_model()

# Set up the Streamlit page configuration
st.set_page_config(
    page_title="Handwritten Digit Classifier",
    page_icon="✅"
)

st.title("Handwritten Digit Classifier")
st.write("Upload an image of a handwritten digit (0-9) and the model will predict it!")

uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Display the uploaded image
    st.image(uploaded_file, caption='Uploaded Image', use_column_width=True)
    st.write("")
    st.write("Classifying...")

    # Preprocess the image
    image_bytes = uploaded_file.getvalue()
    image = Image.open(io.BytesIO(image_bytes))

    # Convert to grayscale
    image = image.convert('L')

    # Resize to 28x28 pixels
    image = image.resize((28, 28))

    # Convert to NumPy array
    image_array = np.array(image)

    # Normalize pixel values
    image_array = image_array / 255.0

    # Reshape for the model input (batch_size, height, width, channels)
    image_array = image_array.reshape(1, 28, 28, 1)

    # Make prediction
    prediction = model.predict(image_array)
    predicted_digit = np.argmax(prediction)

    # Display the result
    st.success(f"The predicted digit is: {predicted_digit}")
    st.write(f"Prediction probabilities: {prediction}")
