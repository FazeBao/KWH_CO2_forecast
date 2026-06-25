#include "main.h"

// void setup() {
//     Serial.begin(115200);
//     delay(2000);

//     Serial.print("\n[*] Dang ket noi WiFi");
//     WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
//     while (WiFi.status() != WL_CONNECTED) {
//         delay(500);
//         Serial.print(".");
//     }
//     Serial.println("\n[*] WiFi OK! IP: " + WiFi.localIP().toString());
// }

// void loop() {
//     // 1. Kiểm tra trạng thái Wi-Fi trước khi gọi
//     if (WiFi.status() == WL_CONNECTED) {
//         HTTPClient http;
//         Serial.println("\n-----------------------------------------");
//         Serial.printf("[API] Dang goi toi: %s\n", API_URL);

//         // 2. Khởi tạo và thực hiện lệnh GET
//         http.begin(API_URL);
//         int httpCode = http.GET();

//         // 3. Xử lý phản hồi từ Server
//         if (httpCode == 200) { // HTTP 200 là thành công
//             String payload = http.getString();
//             Serial.println("[API] Nhan du lieu thanh cong!");
            
//             // 4. Bóc tách chuỗi JSON
//             DynamicJsonDocument doc(1024);
//             DeserializationError error = deserializeJson(doc, payload);

//             if (!error) {
//                 String status = doc["status"];
                
//                 if (status == "success") {
//                     // Trích xuất các trường dữ liệu
//                     float energy = doc["energy"];
//                     float phase_a = doc["phase_a"];
//                     float phase_b = doc["phase_b"];
//                     float phase_c = doc["phase_c"];
//                     String timestamp = doc["timestamp"];

//                     // In ra màn hình để kiểm tra
//                     Serial.printf(" -> Energy : %.2f\n", energy);
//                     Serial.printf(" -> Phase A: %.2f\n", phase_a);
//                     Serial.printf(" -> Phase B: %.2f\n", phase_b);
//                     Serial.printf(" -> Phase C: %.2f\n", phase_c);
//                     Serial.printf(" -> Thoi gian: %s\n", timestamp.c_str());
                    
//                     // TODO: Truyền các biến float này vào hàm AI Model của bạn ở đây!
                    
//                 } else {
//                     Serial.println("[LOI] Database hien dang trong.");
//                 }
//             } else {
//                 Serial.printf("[LOI] Parse JSON that bai: %s\n", error.c_str());
//             }
//         } else {
//             Serial.printf("[LOI] Goi API that bai. Ma loi HTTP: %d\n", httpCode);
//         }

//         // Đóng kết nối để giải phóng RAM cho ESP32
//         http.end(); 
//     } else {
//         Serial.println("[LOI] Mat ket noi WiFi! Vui long kiem tra lai router.");
//     }

//     // Tạm dừng 10 giây trước khi lấy mẫu dữ liệu tiếp theo
//     delay(10000); 
// }
















// --- Cấu hình API Server theo thông tin mới nhất ---
const char* serverUrl = "http://45.119.87.151:3003/api/esp/latest";
const char* apiKey    = "bbae6c1bf18031bb8323c13205000ee43515159f27a95fa8";

// --- Cấu hình TensorFlow Lite Micro Hệ thống ---
namespace {
    tflite::ErrorReporter* error_reporter = nullptr;
    const tflite::Model* model = nullptr;
    tflite::MicroInterpreter* interpreter = nullptr;
    
    // Vùng nhớ đệm tĩnh cấp phát cho TFLite (Lấy từ config.h)
    alignas(16) uint8_t tensor_arena[kTensorArenaSize];
}

// --- Cấu trúc Bộ đệm xoay vòng (Circular Buffer) cho Luồng LAN ---
float lan_buffer[kSequenceLength][kNumFeatures] = {0};
int lan_write_index = 0;
int lan_total_samples = 0;

// --- Cấu trúc Bộ đệm xoay vòng (Circular Buffer) cho Luồng WiFi ---
float wifi_buffer[kSequenceLength][kNumFeatures] = {0};
int wifi_write_index = 0;
int wifi_total_samples = 0;

// Hàm tiện ích: Thêm điểm dữ liệu mới vào bộ đệm xoay vòng tương ứng
void add_sample(float buffer[kSequenceLength][kNumFeatures], int &write_idx, int &total_samples, 
                float hour, float minute, float second, float real, float id) {
    buffer[write_idx][0] = hour;
    buffer[write_idx][1] = minute;
    buffer[write_idx][2] = second;
    buffer[write_idx][3] = real;
    buffer[write_idx][4] = id;

    // Tịnh tiến con trỏ ghi (Xoay vòng về 0 nếu chạm ngưỡng kSequenceLength)
    write_idx = (write_idx + 1) % kSequenceLength;

    // Tích lũy tổng số mẫu cho đến khi đạt ngưỡng tối đa 24
    if (total_samples < kSequenceLength) {
        total_samples++;
    }
}

// Hàm tiện ích: Thực hiện nạp dữ liệu từ bộ đệm vào Tensor và kích hoạt mô hình AI
void run_tiny_inference(float buffer[kSequenceLength][kNumFeatures], int write_idx, const char* stream_label) {
    TfLiteTensor* input = interpreter->input(0);
    int tensor_index = 0;

    // Duyệt mảng xoay vòng từ vị trí cũ nhất đến mới nhất theo đúng trục thời gian tuyến tính
    for (int i = 0; i < kSequenceLength; i++) {
        // Chỉ mục dòng thực tế trong bộ nhớ đệm xoay vòng
        int actual_row = (write_idx + i) % kSequenceLength;

        for (int j = 0; j < kNumFeatures; j++) {
            float raw_val = buffer[actual_row][j];
            
            // Chuẩn hóa Min-Max tĩnh bằng tham số trích xuất từ scaler_data.h
            float scaled_val = (raw_val - X_min[j]) * X_scale[j];

            // Ép kiểu sang định lượng INT8 nếu mô hình yêu cầu nguyên mã hóa
            if (input->type == kTfLiteInt8) {
                input->data.int8[tensor_index] = (int8_t)(scaled_val / input->params.scale + input->params.zero_point);
            } else {
                input->data.f[tensor_index] = scaled_val;
            }
            tensor_index++;
        }
    }

    // Kích hoạt tiến trình suy luận (Inference)
    TfLiteStatus invoke_status = interpreter->Invoke();
    if (invoke_status == kTfLiteOk) {
        TfLiteTensor* output = interpreter->output(0);
        
        // Giải định lượng kết quả đầu ra tùy thuộc cấu trúc kiểu dữ liệu của mô hình
        float out0_scaled = (output->type == kTfLiteInt8) ? (output->data.int8[0] - output->params.zero_point) * output->params.scale : output->data.f[0];
        float out1_scaled = (output->type == kTfLiteInt8) ? (output->data.int8[1] - output->params.zero_point) * output->params.scale : output->data.f[1];

        // Khôi phục giá trị thực tế dựa trên các thông số y_min và y_scale
        float final_prediction_1 = (out0_scaled / y_scale[0]) + y_min[0];
        float final_prediction_2 = (out1_scaled / y_scale[1]) + y_min[1];

        Serial.printf("================ KET QUA DU DOAN [%s] ================\n", stream_label);
        Serial.printf(" -> Gia tri du doan 1: %.4f\n", final_prediction_1);
        Serial.printf(" -> Gia tri du doan 2: %.4f\n", final_prediction_2);
        Serial.println("=====================================================");
    } else {
        Serial.printf("[LOI] Goi ham suy luan Invoke() cho luong %s that bai!\n", stream_label);
    }
}

void setup() {
    Serial.begin(115200);
    delay(2000);

    // 1. Khởi tạo kết nối mạng Wi-Fi
    Serial.print("\n[*] Dang ket noi WiFi");
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
    }
    Serial.println("\n[*] WiFi OK! IP: " + WiFi.localIP().toString());

    // 2. Cấu hình môi trường chạy TensorFlow Lite Micro
    static tflite::MicroErrorReporter micro_error_reporter;
    error_reporter = &micro_error_reporter;

    model = tflite::GetModel(g_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        TF_LITE_REPORT_ERROR(error_reporter, "Model schema khong tuong thich!");
        while (1);
    }

    static tflite::AllOpsResolver resolver;
    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
    interpreter = &static_interpreter;

    // Cấp phát các vùng nhớ Tensor đầu vào/đầu ra
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        TF_LITE_REPORT_ERROR(error_reporter, "Cap phat Tensors cho model that bai!");
        while (1);
    }
    Serial.println("[*] Khoi tao TinyML Pipeline thanh cong.");
}

void loop() {
    if (WiFi.status() == WL_CONNECTED) {
        HTTPClient http;
        Serial.println("\n-----------------------------------------");
        Serial.printf("[API] Dang goi toi: %s\n", serverUrl);

        // Thiết lập endpoint và cấu hình API Key trong Header xác thực
        http.begin(serverUrl);
        http.addHeader("X-API-Key", apiKey);
        
        int httpCode = http.GET();

        if (httpCode == 200) {
            String payload = http.getString();
            Serial.println("[API] Nhan du lieu JSON thanh cong!");
            
            // Tăng dung lượng bộ đệm tài liệu Json để chứa cấu trúc JSON lồng nhau phức tạp
            DynamicJsonDocument doc(2048);
            DeserializationError error = deserializeJson(doc, payload);

            if (!error) {
                // Trỏ trực tiếp vào hai nhánh đối tượng lồng nhau từ Server trả về
                JsonObject lan_node = doc["lan"];
                JsonObject wifi_node = doc["wifi"];

                // XỬ LÝ NHÁNH DỮ LIỆU LAN
                if (!lan_node.isNull()) {
                    float h  = lan_node["hour"];
                    float m  = lan_node["minute"];
                    float s  = lan_node["second"];
                    float r  = lan_node["real"];
                    float id = lan_node["id"];

                    Serial.printf(" -> [LAN] Recv: H:%.0f, M:%.0f, S:%.0f, Real:%.2f, ID:%.0f\n", h, m, s, r, id);
                    
                    // Thêm dữ liệu vào bộ đệm của LAN
                    add_sample(lan_buffer, lan_write_index, lan_total_samples, h, m, s, r, id);
                    Serial.printf(" -> Cua so truot LAN: %d/%d\n", lan_total_samples, kSequenceLength);

                    // Đủ 24 mẫu mới kích hoạt suy luận TinyML tuần tự cho LAN
                    if (lan_total_samples >= kSequenceLength) {
                        run_tiny_inference(lan_buffer, lan_write_index, "LAN");
                    }
                } else {
                    Serial.println("[CANH BAO] Khong tim thay truong du lieu 'lan' trong JSON!");
                }

                // XỬ LÝ NHÁNH DỮ LIỆU WIFI
                if (!wifi_node.isNull()) {
                    float h  = wifi_node["hour"];
                    float m  = wifi_node["minute"];
                    float s  = wifi_node["second"];
                    float r  = wifi_node["real"];
                    float id = wifi_node["id"];

                    Serial.printf(" -> [WIFI] Recv: H:%.0f, M:%.0f, S:%.0f, Real:%.2f, ID:%.0f\n", h, m, s, r, id);
                    
                    // Thêm dữ liệu vào bộ đệm của WiFi
                    add_sample(wifi_buffer, wifi_write_index, wifi_total_samples, h, m, s, r, id);
                    Serial.printf(" -> Cua so truot WIFI: %d/%d\n", wifi_total_samples, kSequenceLength);

                    // Đủ 24 mẫu mới kích hoạt suy luận TinyML tuần tự cho WiFi
                    if (wifi_total_samples >= kSequenceLength) {
                        run_tiny_inference(wifi_buffer, wifi_write_index, "WIFI");
                    }
                } else {
                    Serial.println("[CANH BAO] Khong tim thay truong du lieu 'wifi' trong JSON!");
                }

            } else {
                Serial.printf("[LOI] Parse JSON that bai: %s\n", error.c_str());
            }
        } else {
            Serial.printf("[LOI] Goi API that bai. Ma loi HTTP: %d\n", httpCode);
        }

        // Giải phóng tài nguyên bộ nhớ mạng kết nối
        http.end(); 
    } else {
        Serial.println("[LOI] Mat ket noi WiFi! Vui long kiem tra router.");
    }

    // Chu kỳ lấy mẫu cố định: 10 giây lặp lại hành động gọi một lần
    delay(10000); 
}