import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import json
import os

# --- CẤU HÌNH ĐƯỜNG DẪN VÀ THAM SỐ ---
DATA_PATH = "AI_model/data/blind_data.csv"
OUTPUT_DIR = "AI_model/data/normalize_data/"
SCALER_PATH = "AI_model/data/normalize_data/scaler_params.json"

TIME_STEPS = 24  # Kích thước cửa sổ nhìn về quá khứ 

def load_and_preprocess_data():
    print(f"[*] Đang đọc dữ liệu từ: {DATA_PATH}")
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print(f"[LỖI] Không tìm thấy file {DATA_PATH}. Hãy chắc chắn bạn đang chạy từ thư mục AI_model.")
        return

    # --- 1. XÁC ĐỊNH FEATURES VÀ TARGETS ---
    feature_cols = ['load_history', 'moving_avg', 'hour', 'day_of_week', 'shift']
    target_cols = ['kWh', 'CO2']
    
    # Kiểm tra cột có tồn tại không
    missing_cols = [col for col in feature_cols + target_cols if col not in df.columns]
    if missing_cols:
        print(f"[CẢNH BÁO] Không tìm thấy các cột: {missing_cols}")
        print("Sẽ tự động lấy 5 cột đầu làm Features, 2 cột tiếp theo làm Targets.")
        feature_cols = df.columns[:5].tolist()
        target_cols = df.columns[5:7].tolist()

    X_raw = df[feature_cols].values
    y_raw = df[target_cols].values

    # --- 2. CHUẨN HÓA DỮ LIỆU (SCALING) ---
    print("[*] Đang chuẩn hóa dữ liệu về [0, 1] (Tối ưu cho Lượng tử hóa int8)")
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))
    
    X_scaled = scaler_X.fit_transform(X_raw)
    y_scaled = scaler_y.fit_transform(y_raw)

    # --- 3. LƯU THÔNG SỐ CHUẨN HÓA CHO C++ (ESP32) ---
    print(f"[*] Đang xuất thông số Scaler ra {SCALER_PATH}")
    # Công thức biến đổi trong C++ sau này sẽ là: X_scaled = (X_thực_tế - X_min) * X_scale
    scaler_params = {
        "X_min": scaler_X.data_min_.tolist(),
        "X_scale": scaler_X.scale_.tolist(),
        "y_min": scaler_y.data_min_.tolist(),
        "y_scale": scaler_y.scale_.tolist()
    }
    with open(SCALER_PATH, 'w') as f:
        json.dump(scaler_params, f, indent=4)

    # --- 4. TẠO CỬA SỔ TRƯỢT (SLIDING WINDOW) CHO GRU ---
    print(f"[*] Đang tạo chuỗi thời gian với Time Steps = {TIME_STEPS}")
    X_seq, y_seq = [], []
    
    # Nếu file blind_data.csv có 100 mẫu và TIME_STEPS = 24, 
    # vòng lặp sẽ tạo ra (100 - 24) = 76 chuỗi dữ liệu.
    for i in range(len(X_scaled) - TIME_STEPS):
        X_seq.append(X_scaled[i : i + TIME_STEPS])
        # Mục tiêu là dự báo giá trị ở bước tiếp theo ngay sau cửa sổ
        y_seq.append(y_scaled[i + TIME_STEPS]) 

    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)
    
    print(f"    -> Kích thước Input (X): {X_seq.shape} (Samples, TimeSteps, Features)")
    print(f"    -> Kích thước Target (y): {y_seq.shape} (Samples, Outputs)")

    # --- 5. CHIA TẬP TRAIN & TEST ---
    # Phân chia theo thời gian 
    print("[*] Phân chia tập Train (80%) và Test (20%)")
    split_idx = int(len(X_seq) * 0.8)
    
    X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
    y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]

    # --- 6. LƯU THÀNH FILE .NPY ĐỂ TRAIN ---
    print("[*] Đang lưu các mảng NumPy để phục vụ train_gru.py...")
    np.save(os.path.join(OUTPUT_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(OUTPUT_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(OUTPUT_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(OUTPUT_DIR, "y_test.npy"), y_test)
    
    print("[THÀNH CÔNG] Hoàn tất quá trình tiền xử lý dữ liệu!")

if __name__ == "__main__":
    load_and_preprocess_data()