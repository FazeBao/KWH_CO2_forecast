import pandas as pd
import numpy as np
import os

# Số lượng mẫu 
n_samples = 1000

# 1. Tạo trục thời gian giả định bắt đầu từ ngày hôm nay
dates = pd.date_range(start='2026-06-17', periods=n_samples, freq='h')
df = pd.DataFrame({'datetime': dates})

# 2. Tạo đặc trưng thời gian (Feature 3 & 4)
df['hour'] = df['datetime'].dt.hour
df['day_of_week'] = df['datetime'].dt.dayofweek # thứ

# 3. Phân chia Ca sản xuất (Feature 5)
# Ca 1: 6h-14h | Ca 2: 14h-22h (Thường là cao điểm) | Ca 3: 22h-6h (Thấp điểm)
def get_shift(hour):
    if 6 <= hour < 14: return 1
    elif 14 <= hour < 22: return 2
    else: return 3
df['shift'] = df['hour'].apply(get_shift)

# 4. Giả lập Lịch sử tải điện - kWh (Feature 1)
# Giả sử máy móc tiêu thụ cơ bản khoảng 500 kWh.
np.random.seed(42) # Cố định seed để kết quả không đổi mỗi lần chạy
base_load = 500
loads = []

for _, row in df.iterrows():
    multiplier = 1.0
    
    # Quy luật 1: Tải theo ca
    if row['shift'] == 1: multiplier *= 1.2
    elif row['shift'] == 2: multiplier *= 1.5 # Ca 2 chạy hết công suất
    else: multiplier *= 0.6                   # Ca đêm tắt bớt máy
    
    # Quy luật 2: Cuối tuần (Thứ 7=5, CN=6) xưởng nghỉ hoặc chạy ít
    if row['day_of_week'] >= 5:
        multiplier *= 0.4
        
    # Thêm nhiễu ngẫu nhiên ±10% 
    noise = np.random.normal(0, 0.1 * base_load * multiplier)
    actual_load = (base_load * multiplier) + noise
    loads.append(max(0, actual_load)) # Đảm bảo tải không bị âm

df['load_history'] = np.round(loads, 2)

# 5. Tính Trung bình trượt - Moving Average (Feature 2)
# Tính trung bình điện năng tiêu thụ trong 3 giờ gần nhất
df['moving_avg'] = df['load_history'].rolling(window=3, min_periods=1).mean().round(2)


# 6. TẠO NHÃN (LABELS / TARGETS) CHO MÔ HÌNH

# Mục tiêu là dự báo bước kế tiếp (t+1), nên target của giờ hiện tại chính là load của giờ sau
df['target_kWh'] = df['load_history'].shift(-1)

# Giả sử hệ số phát thải của lưới điện là 0.72 kg CO2 / 1 kWh + một chút sai số đo lường
df['target_CO2'] = (df['target_kWh'] * 0.72 + np.random.normal(0, 5, n_samples)).round(2)

# 7. Dọn dẹp dữ liệu
# Dòng cuối cùng sẽ bị NaN ở target do không có dữ liệu tương lai để shift
df = df.dropna().reset_index(drop=True)

# Bỏ cột datetime vì GRU sẽ không học chuỗi string, nó chỉ cần thứ tự dòng là thời gian
df = df.drop(columns=['datetime'])

# Sắp xếp lại thứ tự cột cho đẹp (5 Input Features -> 2 Output Targets)
cols = ['load_history', 'moving_avg', 'hour', 'day_of_week', 'shift', 'target_kWh', 'target_CO2']
df = df[cols]

# 8. Xuất ra file CSV
current_dir = os.path.dirname(os.path.abspath(__file__))

csv_filename = os.path.join(current_dir, "blind_data.csv")

df.to_csv(csv_filename, index=False)

print(f"Đã tạo thành công {len(df)} mẫu dữ liệu!")
print(f"File được lưu tại: {csv_filename}")

