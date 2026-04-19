{
  "nbformat": 4,
  "nbformat_minor": 0,
  "metadata": {
    "colab": {
      "provenance": []
    },
    "kernelspec": {
      "name": "python3",
      "display_name": "Python 3"
    },
    "language_info": {
      "name": "python"
    }
  },
  "cells": [
    {
      "cell_type": "code",
      "execution_count": 1,
      "metadata": {
        "id": "T6BzhTBLVlLO"
      },
      "outputs": [],
      "source": [
        "import numpy as np\n",
        "import matplotlib.pyplot as plt\n",
        "\n",
        "from tensorflow.keras.datasets import mnist\n",
        "from tensorflow.keras.models import Sequential\n",
        "from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout\n",
        "from tensorflow.keras.utils import to_categorical\n",
        "from tensorflow.keras.optimizers import Adam\n"
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "(X_train, y_train), (X_test, y_test) = mnist.load_data()\n",
        "\n",
        "print(X_train.shape)  # (60000, 28, 28)\n",
        "print(X_test.shape)   # (10000, 28, 28)\n"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "zICj2WIFVsM4",
        "outputId": "955baa77-beb9-4fe9-bd93-8fd48e3e2557"
      },
      "execution_count": 2,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Downloading data from https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz\n",
            "\u001b[1m11490434/11490434\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 0us/step\n",
            "(60000, 28, 28)\n",
            "(10000, 28, 28)\n"
          ]
        }
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "X_train = X_train / 255.0\n",
        "X_test = X_test / 255.0\n"
      ],
      "metadata": {
        "id": "Tp06yi3xVsPf"
      },
      "execution_count": 3,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [
        "X_train = X_train.reshape(-1, 28, 28, 1)\n",
        "X_test = X_test.reshape(-1, 28, 28, 1)\n"
      ],
      "metadata": {
        "id": "ZM0pE_sHVsRx"
      },
      "execution_count": 4,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [
        "y_train = to_categorical(y_train, 10)\n",
        "y_test = to_categorical(y_test, 10)\n"
      ],
      "metadata": {
        "id": "Lnw1np-WVsT_"
      },
      "execution_count": 5,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [
        "model = Sequential()\n",
        "\n",
        "# 1st Convolution + Pooling\n",
        "model.add(Conv2D(32, (3,3), activation=\"relu\", input_shape=(28,28,1)))\n",
        "model.add(MaxPooling2D((2,2)))\n",
        "\n",
        "# 2nd Convolution + Pooling\n",
        "model.add(Conv2D(64, (3,3), activation=\"relu\"))\n",
        "model.add(MaxPooling2D((2,2)))\n",
        "\n",
        "# Flatten\n",
        "model.add(Flatten())\n",
        "\n",
        "# Fully Connected layers\n",
        "model.add(Dense(128, activation=\"relu\"))\n",
        "model.add(Dropout(0.5))   # Overfitting reduce\n",
        "\n",
        "# Output layer\n",
        "model.add(Dense(10, activation=\"softmax\"))\n"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "4JkRe2keVsV9",
        "outputId": "96cf7dcf-2130-4efe-90b6-019f8da479c8"
      },
      "execution_count": 6,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stderr",
          "text": [
            "/usr/local/lib/python3.12/dist-packages/keras/src/layers/convolutional/base_conv.py:113: UserWarning: Do not pass an `input_shape`/`input_dim` argument to a layer. When using Sequential models, prefer using an `Input(shape)` object as the first layer in the model instead.\n",
            "  super().__init__(activity_regularizer=activity_regularizer, **kwargs)\n"
          ]
        }
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "model.compile(\n",
        "    optimizer=Adam(learning_rate=0.001),\n",
        "    loss=\"categorical_crossentropy\",\n",
        "    metrics=[\"accuracy\"]\n",
        ")\n"
      ],
      "metadata": {
        "id": "SBBFqHihVsXT"
      },
      "execution_count": 7,
      "outputs": []
    },
    {
      "cell_type": "code",
      "source": [
        "history = model.fit(\n",
        "    X_train, y_train,\n",
        "    epochs=10,\n",
        "    batch_size=128,\n",
        "    validation_split=0.1\n",
        ")\n"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "aEmJayGzVsZl",
        "outputId": "40563125-917e-4d8d-b0bd-c27403042ca6"
      },
      "execution_count": 8,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Epoch 1/10\n",
            "\u001b[1m422/422\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m45s\u001b[0m 102ms/step - accuracy: 0.8111 - loss: 0.6178 - val_accuracy: 0.9805 - val_loss: 0.0645\n",
            "Epoch 2/10\n",
            "\u001b[1m422/422\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m81s\u001b[0m 101ms/step - accuracy: 0.9690 - loss: 0.1027 - val_accuracy: 0.9873 - val_loss: 0.0432\n",
            "Epoch 3/10\n",
            "\u001b[1m422/422\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m42s\u001b[0m 99ms/step - accuracy: 0.9783 - loss: 0.0759 - val_accuracy: 0.9888 - val_loss: 0.0373\n",
            "Epoch 4/10\n",
            "\u001b[1m422/422\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m82s\u001b[0m 100ms/step - accuracy: 0.9816 - loss: 0.0622 - val_accuracy: 0.9895 - val_loss: 0.0371\n",
            "Epoch 5/10\n",
            "\u001b[1m422/422\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m41s\u001b[0m 98ms/step - accuracy: 0.9857 - loss: 0.0495 - val_accuracy: 0.9895 - val_loss: 0.0346\n",
            "Epoch 6/10\n",
            "\u001b[1m422/422\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m42s\u001b[0m 99ms/step - accuracy: 0.9865 - loss: 0.0419 - val_accuracy: 0.9908 - val_loss: 0.0359\n",
            "Epoch 7/10\n",
            "\u001b[1m422/422\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m81s\u001b[0m 97ms/step - accuracy: 0.9877 - loss: 0.0391 - val_accuracy: 0.9908 - val_loss: 0.0305\n",
            "Epoch 8/10\n",
            "\u001b[1m422/422\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m40s\u001b[0m 95ms/step - accuracy: 0.9903 - loss: 0.0314 - val_accuracy: 0.9917 - val_loss: 0.0312\n",
            "Epoch 9/10\n",
            "\u001b[1m422/422\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m41s\u001b[0m 95ms/step - accuracy: 0.9904 - loss: 0.0290 - val_accuracy: 0.9928 - val_loss: 0.0274\n",
            "Epoch 10/10\n",
            "\u001b[1m422/422\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m42s\u001b[0m 98ms/step - accuracy: 0.9924 - loss: 0.0250 - val_accuracy: 0.9930 - val_loss: 0.0290\n"
          ]
        }
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "loss, acc = model.evaluate(X_test, y_test)\n",
        "print(\"Test Accuracy:\", acc)\n"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "TZ2PJZ3oWs5k",
        "outputId": "15740f36-ca0f-487d-ee5f-6a89463515b0"
      },
      "execution_count": 9,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "\u001b[1m313/313\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m3s\u001b[0m 8ms/step - accuracy: 0.9915 - loss: 0.0259\n",
            "Test Accuracy: 0.993399977684021\n"
          ]
        }
      ]
    },
    {
      "cell_type": "code",
      "source": [
        "pred = model.predict(X_test[:5])\n",
        "print(\"Predicted:\", np.argmax(pred, axis=1))\n",
        "print(\"Actual:\", np.argmax(y_test[:5], axis=1))\n"
      ],
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "OiFkYh36Ws8L",
        "outputId": "c697f4a8-387b-4e66-c719-cdff43b92aa7"
      },
      "execution_count": 10,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "\u001b[1m1/1\u001b[0m \u001b[32m━━━━━━━━━━━━━━━━━━━━\u001b[0m\u001b[37m\u001b[0m \u001b[1m0s\u001b[0m 108ms/step\n",
            "Predicted: [7 2 1 0 4]\n",
            "Actual: [7 2 1 0 4]\n"
          ]
        }
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "a2cf7a2a"
      },
      "source": [
        "# Task\n",
        "Save the trained Keras model, create a Streamlit application to classify handwritten digits from uploaded images using the saved model, and provide instructions on how to run the Streamlit app."
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "1172d455"
      },
      "source": [
        "## Save Keras Model\n",
        "\n",
        "### Subtask:\n",
        "Save the trained Keras model using `model.save('mnist_cnn_model.keras')`.\n"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "30a7be95",
        "outputId": "49cc448b-efde-44f9-ae81-94d67201294b"
      },
      "source": [
        "model.save('mnist_cnn_model.keras')\n",
        "print(\"Model saved as 'mnist_cnn_model.keras'\")"
      ],
      "execution_count": 11,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Model saved as 'mnist_cnn_model.keras'\n"
          ]
        }
      ]
    },
    {
      "cell_type": "code",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "b0e6678a",
        "outputId": "c3b9c7d2-99ff-4204-b115-cb53cf0166c5"
      },
      "source": [
        "print(\"Installing streamlit...\")\n",
        "!pip install streamlit\n",
        "print(\"Streamlit installed.\")"
      ],
      "execution_count": 13,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Installing streamlit...\n",
            "Collecting streamlit\n",
            "  Downloading streamlit-1.54.0-py3-none-any.whl.metadata (9.8 kB)\n",
            "Requirement already satisfied: altair!=5.4.0,!=5.4.1,<7,>=4.0 in /usr/local/lib/python3.12/dist-packages (from streamlit) (5.5.0)\n",
            "Requirement already satisfied: blinker<2,>=1.5.0 in /usr/local/lib/python3.12/dist-packages (from streamlit) (1.9.0)\n",
            "Collecting cachetools<7,>=5.5 (from streamlit)\n",
            "  Downloading cachetools-6.2.6-py3-none-any.whl.metadata (5.6 kB)\n",
            "Requirement already satisfied: click<9,>=7.0 in /usr/local/lib/python3.12/dist-packages (from streamlit) (8.3.1)\n",
            "Requirement already satisfied: gitpython!=3.1.19,<4,>=3.0.7 in /usr/local/lib/python3.12/dist-packages (from streamlit) (3.1.46)\n",
            "Requirement already satisfied: numpy<3,>=1.23 in /usr/local/lib/python3.12/dist-packages (from streamlit) (2.0.2)\n",
            "Requirement already satisfied: packaging>=20 in /usr/local/lib/python3.12/dist-packages (from streamlit) (26.0)\n",
            "Requirement already satisfied: pandas<3,>=1.4.0 in /usr/local/lib/python3.12/dist-packages (from streamlit) (2.2.2)\n",
            "Requirement already satisfied: pillow<13,>=7.1.0 in /usr/local/lib/python3.12/dist-packages (from streamlit) (11.3.0)\n",
            "Collecting pydeck<1,>=0.8.0b4 (from streamlit)\n",
            "  Downloading pydeck-0.9.1-py2.py3-none-any.whl.metadata (4.1 kB)\n",
            "Requirement already satisfied: protobuf<7,>=3.20 in /usr/local/lib/python3.12/dist-packages (from streamlit) (5.29.5)\n",
            "Requirement already satisfied: pyarrow>=7.0 in /usr/local/lib/python3.12/dist-packages (from streamlit) (18.1.0)\n",
            "Requirement already satisfied: requests<3,>=2.27 in /usr/local/lib/python3.12/dist-packages (from streamlit) (2.32.4)\n",
            "Requirement already satisfied: tenacity<10,>=8.1.0 in /usr/local/lib/python3.12/dist-packages (from streamlit) (9.1.2)\n",
            "Requirement already satisfied: toml<2,>=0.10.1 in /usr/local/lib/python3.12/dist-packages (from streamlit) (0.10.2)\n",
            "Requirement already satisfied: tornado!=6.5.0,<7,>=6.0.3 in /usr/local/lib/python3.12/dist-packages (from streamlit) (6.5.1)\n",
            "Requirement already satisfied: typing-extensions<5,>=4.10.0 in /usr/local/lib/python3.12/dist-packages (from streamlit) (4.15.0)\n",
            "Requirement already satisfied: watchdog<7,>=2.1.5 in /usr/local/lib/python3.12/dist-packages (from streamlit) (6.0.0)\n",
            "Requirement already satisfied: jinja2 in /usr/local/lib/python3.12/dist-packages (from altair!=5.4.0,!=5.4.1,<7,>=4.0->streamlit) (3.1.6)\n",
            "Requirement already satisfied: jsonschema>=3.0 in /usr/local/lib/python3.12/dist-packages (from altair!=5.4.0,!=5.4.1,<7,>=4.0->streamlit) (4.26.0)\n",
            "Requirement already satisfied: narwhals>=1.14.2 in /usr/local/lib/python3.12/dist-packages (from altair!=5.4.0,!=5.4.1,<7,>=4.0->streamlit) (2.16.0)\n",
            "Requirement already satisfied: gitdb<5,>=4.0.1 in /usr/local/lib/python3.12/dist-packages (from gitpython!=3.1.19,<4,>=3.0.7->streamlit) (4.0.12)\n",
            "Requirement already satisfied: python-dateutil>=2.8.2 in /usr/local/lib/python3.12/dist-packages (from pandas<3,>=1.4.0->streamlit) (2.9.0.post0)\n",
            "Requirement already satisfied: pytz>=2020.1 in /usr/local/lib/python3.12/dist-packages (from pandas<3,>=1.4.0->streamlit) (2025.2)\n",
            "Requirement already satisfied: tzdata>=2022.7 in /usr/local/lib/python3.12/dist-packages (from pandas<3,>=1.4.0->streamlit) (2025.3)\n",
            "Requirement already satisfied: charset_normalizer<4,>=2 in /usr/local/lib/python3.12/dist-packages (from requests<3,>=2.27->streamlit) (3.4.4)\n",
            "Requirement already satisfied: idna<4,>=2.5 in /usr/local/lib/python3.12/dist-packages (from requests<3,>=2.27->streamlit) (3.11)\n",
            "Requirement already satisfied: urllib3<3,>=1.21.1 in /usr/local/lib/python3.12/dist-packages (from requests<3,>=2.27->streamlit) (2.5.0)\n",
            "Requirement already satisfied: certifi>=2017.4.17 in /usr/local/lib/python3.12/dist-packages (from requests<3,>=2.27->streamlit) (2026.1.4)\n",
            "Requirement already satisfied: smmap<6,>=3.0.1 in /usr/local/lib/python3.12/dist-packages (from gitdb<5,>=4.0.1->gitpython!=3.1.19,<4,>=3.0.7->streamlit) (5.0.2)\n",
            "Requirement already satisfied: MarkupSafe>=2.0 in /usr/local/lib/python3.12/dist-packages (from jinja2->altair!=5.4.0,!=5.4.1,<7,>=4.0->streamlit) (3.0.3)\n",
            "Requirement already satisfied: attrs>=22.2.0 in /usr/local/lib/python3.12/dist-packages (from jsonschema>=3.0->altair!=5.4.0,!=5.4.1,<7,>=4.0->streamlit) (25.4.0)\n",
            "Requirement already satisfied: jsonschema-specifications>=2023.03.6 in /usr/local/lib/python3.12/dist-packages (from jsonschema>=3.0->altair!=5.4.0,!=5.4.1,<7,>=4.0->streamlit) (2025.9.1)\n",
            "Requirement already satisfied: referencing>=0.28.4 in /usr/local/lib/python3.12/dist-packages (from jsonschema>=3.0->altair!=5.4.0,!=5.4.1,<7,>=4.0->streamlit) (0.37.0)\n",
            "Requirement already satisfied: rpds-py>=0.25.0 in /usr/local/lib/python3.12/dist-packages (from jsonschema>=3.0->altair!=5.4.0,!=5.4.1,<7,>=4.0->streamlit) (0.30.0)\n",
            "Requirement already satisfied: six>=1.5 in /usr/local/lib/python3.12/dist-packages (from python-dateutil>=2.8.2->pandas<3,>=1.4.0->streamlit) (1.17.0)\n",
            "Downloading streamlit-1.54.0-py3-none-any.whl (9.1 MB)\n",
            "\u001b[2K   \u001b[90m━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\u001b[0m \u001b[32m9.1/9.1 MB\u001b[0m \u001b[31m65.6 MB/s\u001b[0m eta \u001b[36m0:00:00\u001b[0m\n",
            "\u001b[?25hDownloading cachetools-6.2.6-py3-none-any.whl (11 kB)\n",
            "Downloading pydeck-0.9.1-py2.py3-none-any.whl (6.9 MB)\n",
            "\u001b[2K   \u001b[90m━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\u001b[0m \u001b[32m6.9/6.9 MB\u001b[0m \u001b[31m113.1 MB/s\u001b[0m eta \u001b[36m0:00:00\u001b[0m\n",
            "\u001b[?25hInstalling collected packages: cachetools, pydeck, streamlit\n",
            "  Attempting uninstall: cachetools\n",
            "    Found existing installation: cachetools 7.0.0\n",
            "    Uninstalling cachetools-7.0.0:\n",
            "      Successfully uninstalled cachetools-7.0.0\n",
            "Successfully installed cachetools-6.2.6 pydeck-0.9.1 streamlit-1.54.0\n",
            "Streamlit installed.\n"
          ]
        }
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "3143313f"
      },
      "source": [
        "**Reasoning**:\n",
        "The `streamlit` library has been successfully installed in the previous step. Now, I will re-execute the code to create the `app.py` file with the Streamlit application logic, which was the original intent before the `ModuleNotFoundError`.\n",
        "\n"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "ca60505d",
        "outputId": "670db0eb-4f28-43c6-c9ca-91a0a6dc6f79"
      },
      "source": [
        "import streamlit as st\n",
        "import tensorflow as tf\n",
        "import numpy as np\n",
        "from PIL import Image\n",
        "import io\n",
        "\n",
        "# Load the pre-trained Keras model\n",
        "@st.cache_resource\n",
        "def load_keras_model():\n",
        "    model = tf.keras.models.load_model('mnist_cnn_model.keras')\n",
        "    return model\n",
        "\n",
        "model = load_keras_model()\n",
        "\n",
        "# Set up the Streamlit page configuration\n",
        "st.set_page_config(\n",
        "    page_title=\"Handwritten Digit Classifier\",\n",
        "    page_icon=\"✅\"\n",
        ")\n",
        "\n",
        "st.title(\"Handwritten Digit Classifier\")\n",
        "st.write(\"Upload an image of a handwritten digit (0-9) and the model will predict it!\")\n",
        "\n",
        "uploaded_file = st.file_uploader(\"Choose an image...\", type=[\"png\", \"jpg\", \"jpeg\"])\n",
        "\n",
        "if uploaded_file is not None:\n",
        "    # Display the uploaded image\n",
        "    st.image(uploaded_file, caption='Uploaded Image', use_column_width=True)\n",
        "    st.write(\"\")\n",
        "    st.write(\"Classifying...\")\n",
        "\n",
        "    # Preprocess the image\n",
        "    image_bytes = uploaded_file.getvalue()\n",
        "    image = Image.open(io.BytesIO(image_bytes))\n",
        "\n",
        "    # Convert to grayscale\n",
        "    image = image.convert('L')\n",
        "\n",
        "    # Resize to 28x28 pixels\n",
        "    image = image.resize((28, 28))\n",
        "\n",
        "    # Convert to NumPy array\n",
        "    image_array = np.array(image)\n",
        "\n",
        "    # Normalize pixel values\n",
        "    image_array = image_array / 255.0\n",
        "\n",
        "    # Reshape for the model input (batch_size, height, width, channels)\n",
        "    image_array = image_array.reshape(1, 28, 28, 1)\n",
        "\n",
        "    # Make prediction\n",
        "    prediction = model.predict(image_array)\n",
        "    predicted_digit = np.argmax(prediction)\n",
        "\n",
        "    # Display the result\n",
        "    st.success(f\"The predicted digit is: {predicted_digit}\")\n",
        "    st.write(f\"Prediction probabilities: {prediction}\")\n",
        "\n",
        "    # Display the processed image (optional)\n",
        "    # st.image(image, caption='Processed Image (28x28 grayscale)', use_column_width=False)\n",
        "\n",
        "print(\"Created app.py\")\n",
        "with open('app.py', 'w') as f:\n",
        "    f.write(\"import streamlit as st\\n\")\n",
        "    f.write(\"import tensorflow as tf\\n\")\n",
        "    f.write(\"import numpy as np\\n\")\n",
        "    f.write(\"from PIL import Image\\n\")\n",
        "    f.write(\"import io\\n\\n\")\n",
        "    f.write(\"# Load the pre-trained Keras model\\n\")\n",
        "    f.write(\"@st.cache_resource\\n\")\n",
        "    f.write(\"def load_keras_model():\\n\")\n",
        "    f.write(\"    model = tf.keras.models.load_model('mnist_cnn_model.keras')\\n\")\n",
        "    f.write(\"    return model\\n\\n\")\n",
        "    f.write(\"model = load_keras_model()\\n\\n\")\n",
        "    f.write(\"# Set up the Streamlit page configuration\\n\")\n",
        "    f.write(\"st.set_page_config(\\n\")\n",
        "    f.write(\"    page_title=\\\"Handwritten Digit Classifier\\\",\\n\")\n",
        "    f.write(\"    page_icon=\\\"\\u2705\\\"\\n\")\n",
        "    f.write(\")\\n\\n\")\n",
        "    f.write(\"st.title(\\\"Handwritten Digit Classifier\\\")\\n\")\n",
        "    f.write(\"st.write(\\\"Upload an image of a handwritten digit (0-9) and the model will predict it!\\\")\\n\\n\")\n",
        "    f.write(\"uploaded_file = st.file_uploader(\\\"Choose an image...\\\", type=[\\\"png\\\", \\\"jpg\\\", \\\"jpeg\\\"])\\n\\n\")\n",
        "    f.write(\"if uploaded_file is not None:\\n\")\n",
        "    f.write(\"    # Display the uploaded image\\n\")\n",
        "    f.write(\"    st.image(uploaded_file, caption='Uploaded Image', use_column_width=True)\\n\")\n",
        "    f.write(\"    st.write(\\\"\\\")\\n\")\n",
        "    f.write(\"    st.write(\\\"Classifying...\\\")\\n\\n\")\n",
        "    f.write(\"    # Preprocess the image\\n\")\n",
        "    f.write(\"    image_bytes = uploaded_file.getvalue()\\n\")\n",
        "    f.write(\"    image = Image.open(io.BytesIO(image_bytes))\\n\\n\")\n",
        "    f.write(\"    # Convert to grayscale\\n\")\n",
        "    f.write(\"    image = image.convert('L')\\n\\n\")\n",
        "    f.write(\"    # Resize to 28x28 pixels\\n\")\n",
        "    f.write(\"    image = image.resize((28, 28))\\n\\n\")\n",
        "    f.write(\"    # Convert to NumPy array\\n\")\n",
        "    f.write(\"    image_array = np.array(image)\\n\\n\")\n",
        "    f.write(\"    # Normalize pixel values\\n\")\n",
        "    f.write(\"    image_array = image_array / 255.0\\n\\n\")\n",
        "    f.write(\"    # Reshape for the model input (batch_size, height, width, channels)\\n\")\n",
        "    f.write(\"    image_array = image_array.reshape(1, 28, 28, 1)\\n\\n\")\n",
        "    f.write(\"    # Make prediction\\n\")\n",
        "    f.write(\"    prediction = model.predict(image_array)\\n\")\n",
        "    f.write(\"    predicted_digit = np.argmax(prediction)\\n\\n\")\n",
        "    f.write(\"    # Display the result\\n\")\n",
        "    f.write(\"    st.success(f\\\"The predicted digit is: {predicted_digit}\\\")\\n\")\n",
        "    f.write(\"    st.write(f\\\"Prediction probabilities: {prediction}\\\")\\n\")\n"
      ],
      "execution_count": 14,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stderr",
          "text": [
            "2026-02-06 10:01:51.880 WARNING streamlit.runtime.scriptrunner_utils.script_run_context: Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
            "2026-02-06 10:01:52.091 WARNING streamlit.runtime.scriptrunner_utils.script_run_context: Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
            "2026-02-06 10:01:52.092 WARNING streamlit.runtime.scriptrunner_utils.script_run_context: Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
            "2026-02-06 10:01:52.466 \n",
            "  \u001b[33m\u001b[1mWarning:\u001b[0m to view this Streamlit app on a browser, run it with the following\n",
            "  command:\n",
            "\n",
            "    streamlit run /usr/local/lib/python3.12/dist-packages/colab_kernel_launcher.py [ARGUMENTS]\n",
            "2026-02-06 10:01:52.467 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
            "2026-02-06 10:01:52.468 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
            "2026-02-06 10:01:52.470 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
            "2026-02-06 10:01:52.472 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
            "2026-02-06 10:01:52.472 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
            "2026-02-06 10:01:52.473 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
            "2026-02-06 10:01:52.474 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
            "2026-02-06 10:01:52.475 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
            "2026-02-06 10:01:52.476 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
            "2026-02-06 10:01:52.477 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n",
            "2026-02-06 10:01:52.477 Thread 'MainThread': missing ScriptRunContext! This warning can be ignored when running in bare mode.\n"
          ]
        },
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "Created app.py\n"
          ]
        }
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "8267afc3"
      },
      "source": [
        "**Reasoning**:\n",
        "The `app.py` file has been created. The next step is to provide instructions on how to run the Streamlit application using a shell command.\n",
        "\n"
      ]
    },
    {
      "cell_type": "code",
      "metadata": {
        "colab": {
          "base_uri": "https://localhost:8080/"
        },
        "id": "d27c6d52",
        "outputId": "ea1bae86-aac8-4d28-fba8-aaf94ae20896"
      },
      "source": [
        "print(\"To run the Streamlit app, execute the following command in your terminal:\")\n",
        "print(\"streamlit run app.py\")\n",
        "print(\"This will start the Streamlit server and open the app in your browser.\")"
      ],
      "execution_count": 15,
      "outputs": [
        {
          "output_type": "stream",
          "name": "stdout",
          "text": [
            "To run the Streamlit app, execute the following command in your terminal:\n",
            "streamlit run app.py\n",
            "This will start the Streamlit server and open the app in your browser.\n"
          ]
        }
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "601d46ab"
      },
      "source": [
        "## Final Task\n",
        "\n",
        "### Subtask:\n",
        "Summarize the created files (`mnist_cnn_model.keras` and `app.py`) and confirm that the Streamlit application is ready to be launched following the provided instructions.\n"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {
        "id": "19a81997"
      },
      "source": [
        "## Summary:\n",
        "\n",
        "### Data Analysis Key Findings\n",
        "\n",
        "*   The trained Keras model was successfully saved as `mnist_cnn_model.keras`.\n",
        "*   A Streamlit application file, `app.py`, was generated to classify handwritten digits. This application includes functionality for loading the saved Keras model, allowing users to upload images, preprocessing the uploaded images, performing inference with the loaded model, and displaying the classification results.\n",
        "*   Instructions were provided to run the Streamlit application using the command `streamlit run app.py`.\n",
        "\n",
        "### Insights or Next Steps\n",
        "\n",
        "*   The `app.py` file is now ready to be deployed, allowing users to interact with the handwritten digit classification model through a web interface.\n",
        "*   To launch the application, users need to navigate to the directory containing `app.py` and `mnist_cnn_model.keras` in their terminal and execute the command `streamlit run app.py`.\n"
      ]
    }
  ]
}
