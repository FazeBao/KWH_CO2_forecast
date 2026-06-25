import os
import numpy as np
import tensorflow as tf

# --- CẤU HÌNH ĐƯỜNG DẪN ---
MODEL_PATH = "AI_model/models/gru_model.keras"
DATA_PATH = "AI_model/data/normalize_data/X_train.npy"
TFLITE_OUTPUT_PATH = "AI_model/models/gru_model_int8.tflite"

# Tự động xuất luôn file header cho dự án C++
CPP_HEADER_PATH = "ESP32/include/model_data.h"

def load_representative_data():
    """Tải dữ liệu mẫu để TFLite Converter đo lường dải giá trị (calibration)"""
    print("[*] Đang tải dữ liệu đại diện (Representative Dataset)...")
    try:
        # Ép kiểu về float32 
        X_train = np.load(DATA_PATH).astype(np.float32)
        return X_train
    except FileNotFoundError:
        print("[LỖI] Không tìm thấy X_train.npy. Vui lòng kiểm tra lại quá trình preprocess.")
        exit()

def convert_to_c_array(tflite_model, header_path):
    """Hàm phụ trợ: Biến file .tflite thành mảng byte C++ để nạp vào ESP32"""
    print(f"[*] Đang tạo file C++ Header tại: {header_path}")
    
    # Đảm bảo thư mục tồn tại
    os.makedirs(os.path.dirname(header_path), exist_ok=True)
    
    # Chuyển đổi nhị phân sang định dạng hex của C
    hex_array = [hex(b) for b in tflite_model]
    hex_array_str = ', '.join(hex_array)
    
    # Tạo nội dung file .h
    header_content = f"""#ifndef MODEL_DATA_H_
#define MODEL_DATA_H_

// Kích thước mô hình: {len(tflite_model)} bytes
extern const unsigned char g_model[];
extern const int g_model_len;

#endif // MODEL_DATA_H_
"""
    
    header_content_inline = f"""#ifndef MODEL_DATA_H_
#define MODEL_DATA_H_

// Kích thước mô hình: {len(tflite_model)} bytes
const unsigned char g_model[] = {{
    {hex_array_str}
}};
const int g_model_len = {len(tflite_model)};

#endif // MODEL_DATA_H_
"""
    with open(header_path, "w", encoding="utf-8") as f:
        f.write(header_content_inline)

def quantize_model():
    # 1. Tải mô hình Keras đã huấn luyện
    print(f"[*] Đang tải mô hình gốc từ: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    X_train = load_representative_data()

    # 2. Định nghĩa hàm sinh dữ liệu đại diện
    def representative_data_gen():
        # Lấy khoảng 100 mẫu đầu tiên 
        for i in range(min(100, len(X_train))): 
            input_tensor = np.expand_dims(X_train[i], axis=0)
            yield [input_tensor]

    # 3. Cấu hình TFLite Converter
    print("[*] Đang cấu hình quá trình Lượng tử hóa Full INT8...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    converter.representative_dataset = representative_data_gen
    
    # Ràng buộc sử dụng các phép toán (ops) hỗ trợ INT8
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    
    # Ép kiểu dữ liệu Input và Output thành INT8 
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    # 4. Thực thi chuyển đổi
    print("[*] Đang thực thi chuyển đổi (Quá trình này có thể mất vài giây)...")
    tflite_quant_model = converter.convert()

    # 5. Lưu mô hình .tflite
    print(f"[*] Đang lưu mô hình TFLite tại: {TFLITE_OUTPUT_PATH}")
    with open(TFLITE_OUTPUT_PATH, "wb") as f:
        f.write(tflite_quant_model)
        
    # 6. Xuất file C++ cho ESP32
    convert_to_c_array(tflite_quant_model, CPP_HEADER_PATH)

    print("[THÀNH CÔNG] Lượng tử hóa hoàn tất! Hệ thống đã sẵn sàng để lập trình trên ESP32.")

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 
    quantize_model()