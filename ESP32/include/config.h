// ESP32/include/config.h
#ifndef CONFIG_H_
#define CONFIG_H_

// Cấp phát Bộ nhớ RAM cho TFLite
constexpr int kTensorArenaSize = 150 * 1024; 

// Thông số đầu vào
constexpr int kSequenceLength = 24; 
constexpr int kNumFeatures = 5;     

// Thông số đầu ra
constexpr int kNumOutputs = 2;      


// --- simplePgSQL --- //
// --- Cấu hình WiFi ---
const char* WIFI_SSID = "BKAI";
const char* WIFI_PASSWORD = "BKAITech2026";

// --- Cấu hình PostgreSQL ---
const char* PG_HOST = "45.119.87.151";     // IP của máy chạy PostgreSQL
const int PG_PORT = 5432;
const char* PG_USER = "nhatthong_admin";          // Tên user database
const char* PG_PASSWORD = "bloc15000_since2k2"; // Mật khẩu database
const char* PG_DBNAME = "nhatthong";      // Tên database 

#endif // CONFIG_H_