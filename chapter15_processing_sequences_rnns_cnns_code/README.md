# Chapter 15 — Processing Sequences Using RNNs and CNNs

Bộ lab Python thực hành độc lập theo các chủ đề trong Chapter 15 của *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow, 3rd Edition*.

> Đây là phần code tự biên soạn để học và chạy thí nghiệm, không phải bản sao nguyên văn code của tác giả. Chương dùng ví dụ Chicago Transit Authority (CTA) daily bus/rail ridership; các lab có thể dùng CSV đó hoặc tự tạo dữ liệu tổng hợp để bạn chạy pipeline khi chưa có dataset.

## 1. Nội dung các file

| File | Nội dung | Phụ thuộc chính |
|---|---|---|
| `00_rnn_unrolling_numpy.py` | Recurrent neuron/layer, hidden state, unrolling theo thời gian | NumPy |
| `01_backpropagation_through_time.py` | BPTT và gradient qua chuỗi với `GradientTape` | TensorFlow |
| `02_time_series_exploration_and_windows.py` | Khám phá chuỗi CTA, weekly seasonality, differencing, sliding windows | Pandas, NumPy, Matplotlib |
| `03_naive_and_sarima_baselines.py` | Weekly naive baseline, ARIMA/SARIMA seasonal baseline | Statsmodels |
| `04_linear_model_forecasting.py` | Dense/linear model forecast bước kế tiếp | TensorFlow |
| `05_simple_rnn_forecasting.py` | Univariate forecasting với SimpleRNN | TensorFlow |
| `06_deep_and_multivariate_rnn.py` | Deep RNN, multivariate bus/rail forecasting | TensorFlow |
| `07_multi_step_forecasting.py` | Forecast 14 bước: recursive vs direct multi-output | TensorFlow |
| `08_rnn_gradient_stability_dropout.py` | Gradient clipping, dropout, recurrent dropout | TensorFlow |
| `09_custom_layer_normalized_rnn_cell.py` | Custom RNN cell với Layer Normalization | TensorFlow |
| `10_lstm_and_gru_comparison.py` | So sánh SimpleRNN, LSTM và GRU trên chuỗi dài | TensorFlow |
| `11_conv1d_gru_hybrid.py` | Conv1D downsampling + GRU | TensorFlow |
| `12_conv1d_only_sequence_forecasting.py` | Sequence modeling bằng 1D CNN | TensorFlow |
| `13_wavenet_causal_dilated_cnn.py` | Causal Conv1D, dilation rates, WaveNet giản lược | TensorFlow |
| `14_mc_dropout_forecast_intervals.py` | Monte Carlo Dropout và khoảng dự báo | TensorFlow |
| `15_seq2seq_next_step_dataset.py` | Sequence-to-sequence dataset và multi-feature output | TensorFlow |

`common.py` chứa các hàm tải/chuẩn hóa dữ liệu dùng chung.

## 2. Cài đặt trên Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

TensorFlow có thể cần wheel phù hợp với phiên bản Python và nền tảng. Nếu cài đặt gặp lỗi, kiểm tra phiên bản Python mà TensorFlow hỗ trợ trong môi trường của bạn trước khi cài.

## 3. Dataset Chicago CTA

Chương sử dụng daily boarding totals với các trường như `service_date`, `day_type`, `bus`, `rail`, `total`. Đặt file CSV vào:

```text
datasets/CTA_-_Ridership_-_Daily_Boarding_Totals.csv
```

`common.py` đổi tên cột, sắp xếp theo ngày, loại bản ghi trùng và tạo daily frequency. Nếu file không tồn tại, code sẽ sinh dữ liệu tổng hợp có weekly seasonality. Dữ liệu tổng hợp giúp kiểm tra code; nó **không** tái tạo các MAE hay kết quả ridership trong sách.

## 4. Chạy các lab

Bắt đầu bằng các lab không cần TensorFlow:

```bash
python 00_rnn_unrolling_numpy.py
python 02_time_series_exploration_and_windows.py
python 03_naive_and_sarima_baselines.py
```

Sau khi cài TensorFlow:

```bash
python 01_backpropagation_through_time.py
python 04_linear_model_forecasting.py
python 05_simple_rnn_forecasting.py
python 06_deep_and_multivariate_rnn.py
python 07_multi_step_forecasting.py
python 08_rnn_gradient_stability_dropout.py
python 09_custom_layer_normalized_rnn_cell.py
python 10_lstm_and_gru_comparison.py
python 11_conv1d_gru_hybrid.py
python 12_conv1d_only_sequence_forecasting.py
python 13_wavenet_causal_dilated_cnn.py
python 14_mc_dropout_forecast_intervals.py
python 15_seq2seq_next_step_dataset.py
```

Một số model training được giới hạn epoch thấp để demo nhanh. Tăng `epochs`, thay đổi `batch_size`, `seq_length`, số units hoặc learning rate để thí nghiệm thêm.

## 5. Các khái niệm quan trọng

- RNN input thường có shape `[batch, time_steps, features]`.
- `return_sequences=True` trả về output tại mọi time step; cần cho recurrent layer đứng trước một recurrent layer khác hoặc sequence-to-sequence head.
- `timeseries_dataset_from_array()` tạo sliding windows; chia train/validation/test theo thời gian để tránh leakage.
- Weekly naive forecast là baseline quan trọng khi chuỗi có weekly seasonality.
- ARMA cần chuỗi đủ stationary; ARIMA thêm differencing (`d`); SARIMA thêm seasonal terms (`P`, `D`, `Q`, `s`).
- LSTM có input/forget/output gates; GRU dùng update/reset gates với trạng thái gọn hơn.
- `recurrent_dropout`, gradient clipping và Layer Normalization là các cách xử lý khó khăn khi train RNN dài.
- Conv1D, causal padding và dilation cho phép CNN xử lý sequence dài; WaveNet tăng receptive field nhờ dilation rates tăng theo cấp số nhân.
- Recursive forecasting có thể cộng dồn lỗi; direct multi-step prediction dự báo nhiều bước cùng lúc.

## 6. Giới hạn xác thực

Các file được kiểm tra cú pháp Python và gói ZIP. Các lab NumPy/Pandas/Statsmodels được chạy thử ở môi trường đóng gói nếu các dependency tương ứng có sẵn. Môi trường tạo gói hiện không có TensorFlow, vì vậy các lab TensorFlow chỉ được kiểm tra cú pháp; chưa xác nhận kết quả huấn luyện/runtime trên máy này.
