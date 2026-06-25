import os
import numpy as np
import tensorflow as tf
import json
import pandas as pd

# --- CẤU HÌNH ĐƯỜNG DẪN ---
MODEL_PATH = "AI_model/models/gru_model.keras"
SCALER_PATH = "AI_model/data/normalize_data/scaler_params.json"

def predict_future():
    # 1. Tải file Scaler chứa Min/Max của tập Train
    print("[*] Đang tải thông số chuẩn hóa...")
    with open(SCALER_PATH, 'r') as f:
        scaler = json.load(f)
    
    X_min = np.array(scaler['X_min'])
    X_scale = np.array(scaler['X_scale'])
    y_min = np.array(scaler['y_min'])
    y_scale = np.array(scaler['y_scale'])

    # 2. Tải mô hình AI
    print("[*] Đang tải mô hình GRU...")
    model = tf.keras.models.load_model(MODEL_PATH)

    # 3. GIẢ LẬP DỮ LIỆU CỦA "HÔM NAY"
    # Trong thực tế, sẽ lấy dữ liệu này từ Database hoặc Cảm biến.
    # Ở đây  tạo ngẫu nhiên 24 dòng x 5 cột (5 features) để mô phỏng.
    print("[*] Đang đọc dữ liệu 24 giờ qua (Hôm nay)...")
    
    # [load_history, moving_avg, hour, day_of_week, shift]
    # Giả sử đây là thông số của 24 giờ gần nhất
    today_raw_data = []
    for h in range(24):
        today_raw_data.append([
            131225,          # load_history (vd: 600 kWh)
            52,              # moving_avg
            23,              # hour (0 - 23)
            7.666667,        # day_of_week (vd: Thứ Tư = 3)
            8                # shift (Ca làm việc)
        ])
    
    today_raw_data = np.array(today_raw_data) 

    # 4. CHUẨN HÓA DỮ LIỆU MỚI (Dùng công thức tĩnh)
    # Công thức: X_scaled = (X_thực_tế - X_min) * X_scale
    today_scaled = (today_raw_data - X_min) * X_scale

    # TFLite và Keras yêu cầu đầu vào dạng 3D tensor: (Batch_size, Time_steps, Features)
    input_tensor = np.expand_dims(today_scaled, axis=0) # Kích thước biến thành: (1, 24, 5)

    # 5. DỰ ĐOÁN
    print("[*] Đang dự đoán cho khoảng thời gian tiếp theo...")
    prediction_scaled = model.predict(input_tensor, verbose=0) 

    # 6. GIẢI CHUẨN HÓA KẾT QUẢ
    # Công thức: Y_thực_tế = (Y_scaled / y_scale) + y_min
    prediction_real = (prediction_scaled[0] / y_scale) + y_min

    predicted_kWh = prediction_real[0]
    predicted_CO2 = prediction_real[1]

    print("\n" + "="*50)
    print(" KẾT QUẢ DỰ BÁO CHO BƯỚC TIẾP THEO (NGÀY MAI/GIỜ TỚI) ")
    print("="*50)
    print(f" -> Tiêu thụ điện năng dự kiến : {predicted_kWh:.2f} kWh")
    print(f" -> Lượng phát thải dự kiến    : {predicted_CO2:.2f} kg CO2")
    print("="*50 + "\n")

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    predict_future()