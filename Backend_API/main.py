from fastapi import FastAPI, HTTPException
import psycopg2
from psycopg2.extras import RealDictCursor
import uvicorn
from flask import Flask, request, jsonify
import psycopg2
from psycopg2.extras import RealDictCursor
import asyncio

# Khởi tạo ứng dụng FastAPI
app = FastAPI()


# Thông tin kết nối lấy từ file test.py của bạn
DB_CONFIG = {
    "host": "45.119.87.151",      
    "port": "5432",           
    "database": "test_iot_db", 
    "user": "test_iot",
    "password": "123456789"
}


# Biến toàn cục (Cache) lưu trữ dữ liệu mới nhất cho từng bảng
latest_wifi_data = {"status": "empty", "message": "Chưa có dữ liệu WiFi hoặc server đang khởi động"}
latest_lan_data = {"status": "empty", "message": "Chưa có dữ liệu LAN hoặc server đang khởi động"}

# Hàm hỗ trợ kết nối DB
def get_db_connection():
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        return conn
    except Exception as e:
        print(f"Lỗi kết nối DB: {e}")
        return None

# Tiến trình chạy ngầm: Cập nhật dữ liệu từ cả 2 bảng mỗi 10 giây
async def fetch_latest_data_task():
    global latest_wifi_data, latest_lan_data
    while True:
        try:
            conn = get_db_connection()
            if conn:
                cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
                
                # 1. Lấy dòng cuối cùng từ bảng test_wifi
                query_wifi = """
                    SELECT hour, minute, second, real 
                    FROM test_wifi
                    ORDER BY id DESC 
                    LIMIT 1;
                """
                cursor.execute(query_wifi)
                row_wifi = cursor.fetchone()
                if row_wifi:
                    latest_wifi_data = {
                        "status": "success", 
                        "hour": float(row_wifi['hour']) if row_wifi['hour'] is not None else 0.0,
                        "minute": float(row_wifi['minute']) if row_wifi['minute'] is not None else 0.0,
                        "second": float(row_wifi['second']) if row_wifi['second'] is not None else 0.0,
                        "real": float(row_wifi['real']) if row_wifi['real'] is not None else 0.0
                    }
                
                # 2. Lấy dòng cuối cùng từ bảng test_lan
                query_lan = """
                    SELECT hour, minute, second, real 
                    FROM test_lan
                    ORDER BY id DESC 
                    LIMIT 1;
                """
                cursor.execute(query_lan)
                row_lan = cursor.fetchone()
                if row_lan:
                    latest_lan_data = {
                        "status": "success", 
                        "hour": float(row_lan['hour']) if row_lan['hour'] is not None else 0.0,
                        "minute": float(row_lan['minute']) if row_lan['minute'] is not None else 0.0,
                        "second": float(row_lan['second']) if row_lan['second'] is not None else 0.0,
                        "real": float(row_lan['real']) if row_lan['real'] is not None else 0.0
                    }
                    
                cursor.close()
                conn.close()
        except Exception as e:
            print(f"Lỗi khi tiến trình ngầm lấy dữ liệu: {e}")
        
        # Ngủ 10 giây trước khi lặp lại cập nhật dữ liệu
        await asyncio.sleep(10)

# Khởi chạy Background Task và xuất link truy cập ra Terminal
@app.on_event("startup")
async def startup_event():
    print("\n" + "="*60)
    print("🚀 Server FastAPI đã khởi động thành công!")
    print("👉 API cho mạch kết nối WIFI:  http://localhost:8000/api/get-wifi-data")
    print("👉 API cho mạch kết nối LAN:   http://localhost:8000/api/get-lan-data")
    print("="*60 + "\n")
    
    # Kích hoạt vòng lặp lấy dữ liệu ngầm
    asyncio.create_task(fetch_latest_data_task())

# API Endpoint số 1: Trả về dữ liệu mới nhất của bảng test_wifi
@app.get("/api/get-wifi-data")
def get_wifi_data():
    return latest_wifi_data

# API Endpoint số 2: Trả về dữ liệu mới nhất của bảng test_lan
@app.get("/api/get-lan-data")
def get_lan_data():
    return latest_lan_data

# API kiểm tra trạng thái hoạt động chung của Server
@app.get("/")
def read_root():
    return {"message": "API Server đang hoạt động tốt!"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)