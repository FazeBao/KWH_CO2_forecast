#ifndef SCALER_DATA_H_
#define SCALER_DATA_H_

// Thông số chuẩn hóa Đầu vào (Input)
// [load_history, moving_avg, hour, day_of_week, shift]
const float X_min[5]   = {81.1f, 101.93f, 0.0f, 0.0f, 1.0f};
const float X_scale[5] = {0.0010440048f, 0.0012705673f, 0.0434782608f, 0.1666666666f, 0.5f};

// Thông số giải chuẩn hóa Đầu ra (Output)
// [kWh, CO2]
const float y_min[2]   = {81.1f, 57.35f};
const float y_scale[2] = {0.0010440048f, 0.0014626725f};

#endif // SCALER_DATA_H_