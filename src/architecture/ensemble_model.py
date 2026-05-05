import tensorflow as tf
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Conv2D, Flatten, concatenate, Dropout, Bidirectional
from tensorflow.keras.models import Model

def build_multimodal_phish_detector(vocab_size, max_url_len=200):
    # --- STREAM 1: URL Analysis (Bi-LSTM) ---
    url_input = Input(shape=(max_url_len,), name="url_input")
    x1 = Embedding(input_dim=vocab_size, output_dim=64)(url_input)
    x1 = Bidirectional(LSTM(64))(x1)
    x1 = Dense(32, activation='relu')(x1)

    # --- STREAM 2: Visual Analysis (CNN) ---
    image_input = Input(shape=(224, 224, 3), name="image_input")
    x2 = Conv2D(32, (3, 3), activation='relu')(image_input)
    x2 = tf.keras.layers.MaxPooling2D(2, 2)(x2)
    x2 = Conv2D(64, (3, 3), activation='relu')(x2)
    x2 = Flatten()(x2)
    x2 = Dense(64, activation='relu')(x2)

    # --- THE FUSION LAYER ---
    merged = concatenate([x1, x2])
    
    # --- DECISION LAYERS ---
    z = Dense(64, activation='relu')(merged)
    z = Dropout(0.5)(z)
    output = Dense(1, activation='sigmoid')(z)

    model = Model(inputs=[url_input, image_input], outputs=output)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    return model

if __name__ == "__main__":
    # Check if architecture is valid
    my_model = build_multimodal_phish_detector(vocab_size=100)
    my_model.summary()