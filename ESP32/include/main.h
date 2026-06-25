#ifndef MAIN_H
#define MAIN_H

#include <Arduino.h>
#include <WiFi.h>
// #include <SimplePgSQL.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>

// --- Thư viện TensorFlow Lite Micro ---
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"

// --- Các file cấu hình và dữ liệu ---
#include "config.h"
#include "model_data.h"
#include "scaler_data.h"

#define WIFI_SSID "BKAI"
#define WIFI_PASSWORD "BKAITech2026"

#define API_URL "http://192.168.1.71:8000/api/get-power-data"

#endif // MAIN_H