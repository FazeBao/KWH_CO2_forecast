import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import json

# --- CẤU HÌNH ĐƯỜNG DẪN ---
MODEL_PATH = "AI_model/models/gru_model.keras"
DATA_DIR = "AI_model/data/normalize_data/"
SCALER_PATH = os.path.join(DATA_DIR, "scaler_params.json")

def evaluate_model():
    # 1. Tải mô hình
    print("[*] Đang tải mô hình...")
    model = tf.keras.models.load_model(MODEL_PATH)

    # 2. Tải dữ liệu test (Dữ liệu mà mô hình chưa từng thấy khi train)
    print("[*] Đang tải dữ liệu Test...")
    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

    # 3. Chạy suy luận (Inference)
    print("[*] Đang thực hiện dự đoán...")
    y_pred = model.predict(X_test)

    # 4. Giải chuẩn hóa (Inverse Transform) để xem giá trị thực (kWh, CO2)
    print("[*] Đang giải chuẩn hóa dữ liệu...")
    with open(SCALER_PATH, 'r') as f:
        scaler_params = json.load(f)
    
    y_min = np.array(scaler_params['y_min'])
    y_scale = np.array(scaler_params['y_scale'])

    # Công thức toán học: Giá trị thực = (Giá trị [0,1] / Scale) + Min
    y_test_real = (y_test / y_scale) + y_min
    y_pred_real = (y_pred / y_scale) + y_min

    # Tách riêng 2 cột (Cột 0 là kWh, Cột 1 là CO2)
    kWh_true, CO2_true = y_test_real[:, 0], y_test_real[:, 1]
    kWh_pred, CO2_pred = y_pred_real[:, 0], y_pred_real[:, 1]

    # 5. Tính toán sai số trung bình tuyệt đối (MAE) trên giá trị thực
    mae_kWh = np.mean(np.abs(kWh_true - kWh_pred))
    mae_CO2 = np.mean(np.abs(CO2_true - CO2_pred))
    print("\n[*] Đánh giá độ lệch thực tế (MAE):")
    print(f"    -> Sai số dự báo điện năng: lệch trung bình {mae_kWh:.2f} kWh")
    print(f"    -> Sai số dự báo phát thải: lệch trung bình {mae_CO2:.2f} CO2\n")

    # 6. Vẽ biểu đồ trực quan
    print("[*] Đang mở biểu đồ kết quả (Vui lòng tắt cửa sổ biểu đồ để kết thúc chương trình)...")
    plt.figure(figsize=(14, 5))

    # --- Biểu đồ 1: kWh ---
    plt.subplot(1, 2, 1)
    plt.plot(kWh_true, label='Thực tế (Actual)', color='blue', marker='o', markersize=4)
    plt.plot(kWh_pred, label='Dự đoán (Predicted)', color='red', linestyle='dashed', marker='x', markersize=4)
    plt.title('Dự báo Tiêu thụ Điện năng (kWh)')
    plt.xlabel('Thời gian (Bước test)')
    plt.ylabel('kWh')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)

    # --- Biểu đồ 2: CO2 ---
    plt.subplot(1, 2, 2)
    plt.plot(CO2_true, label='Thực tế (Actual)', color='green', marker='o', markersize=4)
    plt.plot(CO2_pred, label='Dự đoán (Predicted)', color='orange', linestyle='dashed', marker='x', markersize=4)
    plt.title('Dự báo Phát thải (CO2)')
    plt.xlabel('Thời gian (Bước test)')
    plt.ylabel('Lượng CO2')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    evaluate_model()