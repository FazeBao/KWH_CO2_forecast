import requests
import time

# Thông tin Server từ người hướng dẫn
url = "http://45.119.87.151:3003/api/esp/latest"
headers = {
    "X-API-Key": "bbae6c1bf18031bb8323c13205000ee43515159f27a95fa8"
}

def test_api():
    print(f"Đang gửi request tới: {url}...")
    try:
        # Thực hiện lệnh GET kèm theo header chứa API Key
        response = requests.get(url, headers=headers, timeout=5)
        
        # Kiểm tra mã trạng thái HTTP (200 là thành công)
        if response.status_code == 200:
            print("✅ Kết nối thành công! Dữ liệu nhận được:")
            # In dữ liệu JSON ra màn hình
            print(response.json())
        else:
            print(f"❌ Lỗi HTTP: {response.status_code}")
            print(f"Chi tiết lỗi: {response.text}")
            
    except requests.exceptions.RequestException as e:
        print(f"❌ Lỗi kết nối mạng hoặc server không phản hồi: {e}")

if __name__ == "__main__":
    # Chạy thử 1 lần
    test_api()
    
    # Nếu bạn muốn test tự động gọi lại sau mỗi 10 giây (giống ESP32), 
    # hãy bỏ comment đoạn code bên dưới:
    # 
    # while True:
    #     time.sleep(10)
    #     print("\n--- Gọi lại API ---")
    #     test_api()