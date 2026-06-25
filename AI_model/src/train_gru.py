import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, GRU, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# --- CẤU HÌNH ĐƯỜNG DẪN ---
DATA_DIR = "AI_model/data/normalize_data/"
MODEL_DIR = "AI_model/models/"
MODEL_PATH = os.path.join(MODEL_DIR, "gru_model.keras")

# Tự động tạo thư mục models nếu chưa có
os.makedirs(MODEL_DIR, exist_ok=True)

# --- THÔNG SỐ HUẤN LUYỆN ---
GRU_UNITS = 32
LEARNING_RATE = 0.001
EPOCHS = 200
BATCH_SIZE = 16

def load_data():
    print("[*] Đang tải dữ liệu huấn luyện...")
    try:
        X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
        y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
        X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
        y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))
        return X_train, y_train, X_test, y_test
    except FileNotFoundError:
        print("[LỖI] Không tìm thấy dữ liệu. Hãy chắc chắn bạn đã chạy preprocess.py thành công.")
        exit()

def build_model(input_shape, output_shape):
    print(f"[*] Đang khởi tạo mô hình GRU 1 lớp (Units: {GRU_UNITS})...")
    model = Sequential([
        Input(shape=input_shape), 
        
        GRU(units=GRU_UNITS, return_sequences=False, unroll=True),
        
        # Lớp Dense xuất kết quả
        Dense(units=output_shape, activation='linear')
    ])
    
    # Sử dụng hàm mất mát MSE cho bài toán dự báo hồi quy
    optimizer = Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    
    return model

def train():
    # 1. Tải dữ liệu
    X_train, y_train, X_test, y_test = load_data()
    
    # input_shape sẽ là (TIME_STEPS, FEATURES) -> ví dụ: (24, 5)
    input_shape = (X_train.shape[1], X_train.shape[2])
    output_shape = y_train.shape[1] # Bằng 2 (kWh và CO2)
    
    # 2. Xây dựng kiến trúc
    model = build_model(input_shape, output_shape)
    model.summary()
    
    # 3. Kỹ thuật Early Stopping để chống Overfitting
    # Nếu trong 10 epochs liên tiếp loss trên tập test không giảm, quá trình train sẽ dừng sớm
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    # 4. Bắt đầu huấn luyện
    print("[*] Bắt đầu quá trình huấn luyện...")
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test),
        callbacks=[early_stop],
        verbose=1
    )
    
    # 5. Đánh giá sơ bộ
    print("[*] Đánh giá trên tập Test:")
    loss, mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"    -> Test Loss (MSE): {loss:.4f}")
    print(f"    -> Test MAE: {mae:.4f}")
    
    # 6. Lưu mô hình gốc (.keras)
    print(f"[*] Đang lưu mô hình tại: {MODEL_PATH}")
    model.save(MODEL_PATH)
    print("[THÀNH CÔNG] Đã huấn luyện và lưu mô hình GRU!")

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
    train()