# Chapter 18 — Reinforcement Learning

Bộ lab Python thực hành được biên soạn theo nội dung **Chapter 18: Reinforcement Learning** trong *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow, 3rd Edition*.

Đây là các triển khai học tập độc lập, không phải bản sao nguyên văn code của tác giả. Các khái niệm được sắp theo mạch chương: agent–environment loop, Markov chains/MDPs, Bellman/value iteration, TD/Q-learning, policy gradients, DQN và các biến thể. Một số script là bài tập/mở rộng có ghi chú rõ.

## 1. Nội dung từng lab

| File | Chủ đề | Phụ thuộc chính |
|---|---|---|
| `00_rl_environment_and_agent_basics.py` | Agent, Environment, observation, action, reward; random CartPole baseline | Gymnasium |
| `01_markov_chain_and_mdp_simulation.py` | Markov chain và mô phỏng MDP ba trạng thái trong sách | NumPy |
| `02_bellman_value_iteration_q_iteration.py` | Bellman equation, Value Iteration, Q-Value Iteration | NumPy |
| `03_td_learning_and_tabular_q_learning.py` | TD(0), tabular Q-Learning, learning-rate decay | NumPy |
| `04_exploration_epsilon_greedy_and_count_bonus.py` | Exploration vs exploitation, epsilon-greedy, count bonus | NumPy |
| `05_discounted_returns_and_advantages.py` | Discounted returns và normalized advantages | NumPy |
| `06_policy_network_cartpole.py` | Neural-network policy cho CartPole | TensorFlow |
| `07_reinforce_cartpole.py` | REINFORCE / Policy Gradients cho CartPole | TensorFlow, Gymnasium |
| `08_dqn_cartpole_basic.py` | Deep Q-Network, epsilon-greedy, replay buffer | TensorFlow, Gymnasium |
| `09_dqn_fixed_target_network.py` | Fixed Q-value targets / target network | TensorFlow, Gymnasium |
| `10_double_dqn_cartpole.py` | Double DQN | TensorFlow, Gymnasium |
| `11_dueling_dqn_architecture.py` | Dueling DQN value/advantage streams | TensorFlow |
| `12_prioritized_experience_replay.py` | Prioritized Experience Replay (PER) và importance weights | NumPy |
| `13_double_dueling_dqn_per_cartpole.py` | Kết hợp Double + Dueling + PER trên CartPole | TensorFlow, Gymnasium |
| `14_actor_critic_cartpole.py` | Actor-Critic minh họa cho CartPole | TensorFlow, Gymnasium |
| `15_lunarlander_reinforce_exercise.py` | Bài tập REINFORCE trên LunarLander (bài gốc dùng v2; mặc định v3 trên Gymnasium mới) | TensorFlow, Gymnasium Box2D |
| `16_dqn_breakout_atari_extension.py` | Tiền xử lý grayscale/frame stack cho bài tập Breakout | NumPy; Atari dependencies chỉ khi tích hợp env |
| `17_rl_algorithm_landscape.py` | Ghi chú AlphaGo, A3C, A2C, SAC, PPO, curiosity, POET | Python chuẩn |
| `common.py` | Seed, Gymnasium API adapter, uniform ReplayBuffer | NumPy; TensorFlow/Gymnasium optional |

## 2. Cài đặt trên Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu bạn chỉ muốn chạy các lab NumPy, có thể cài tối thiểu:

```bash
pip install "numpy>=1.24"
```

Để chạy CartPole:

```bash
pip install "tensorflow>=2.15" "gymnasium[classic-control]>=0.29"
```

Để chạy thêm LunarLander (Box2D):

```bash
pip install "gymnasium[box2d]>=0.29"
```

TensorFlow có thể cần cấu hình riêng tùy Python, hệ điều hành và GPU. Cài TensorFlow CPU trước nếu muốn xác nhận pipeline cơ bản.

## 3. Chạy thử nhanh

Các lab NumPy không cần TensorFlow hay Gymnasium:

```bash
python 01_markov_chain_and_mdp_simulation.py
python 02_bellman_value_iteration_q_iteration.py
python 03_td_learning_and_tabular_q_learning.py
python 04_exploration_epsilon_greedy_and_count_bonus.py
python 05_discounted_returns_and_advantages.py
python 12_prioritized_experience_replay.py
python 17_rl_algorithm_landscape.py
```

Chạy CartPole với random agent để kiểm tra environment:

```bash
python 00_rl_environment_and_agent_basics.py --episodes 3
```

Train REINFORCE:

```bash
python 07_reinforce_cartpole.py --episodes 250
```

Train DQN:

```bash
python 08_dqn_cartpole_basic.py --episodes 300
python 09_dqn_fixed_target_network.py --episodes 350
python 10_double_dqn_cartpole.py --episodes 350
python 13_double_dueling_dqn_per_cartpole.py --episodes 300
```

Train LunarLander (tùy chọn, tốn thời gian hơn):

```bash
python 15_lunarlander_reinforce_exercise.py --episodes 500
```

Các mô hình `.keras` và log nếu có sẽ được lưu trong `outputs/`.

## 4. Thứ tự học đề xuất

`00 → 01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09 → 10 → 11 → 12 → 13 → 14 → 15 → 16 → 17`

Nên nắm vững:

1. **MDP + Bellman:** hiểu state, action, transition probability, reward, discount factor, value và Q-value.
2. **Q-Learning vs Policy Gradients:** off-policy value learning so với on-policy policy optimization.
3. **DQN stability:** replay buffer, target network, Double DQN, Dueling DQN và PER.

## 5. Lưu ý về Gymnasium API

Sách sử dụng API Gym cũ (`reset()` trả observation và `step()` trả 4 giá trị). Bộ lab sử dụng Gymnasium API mới (`reset()` trả `(observation, info)` và `step()` trả `(observation, reward, terminated, truncated, info)`) thông qua `common.py` để thống nhất cách gọi. Khi tính target Q-value, `terminated` được dùng làm cờ terminal; `truncated` là kết thúc do giới hạn thời gian và vẫn có thể bootstrap.

## 6. Atari / Breakout

`16_dqn_breakout_atari_extension.py` chỉ cung cấp phần tiền xử lý frame crop/grayscale/resize/stack để chuẩn bị state. Nó **không tự tải Atari ROM, không tự chạy training Breakout**, và không bao gồm bộ DQN convolutional hoàn chỉnh. Bài tập sách yêu cầu kiểm tra điều kiện license của ROM, crop/downsample ảnh, ghép một số frame liên tiếp và dùng CNN; đây là bài mở rộng đáng kể, nên được tách riêng khỏi các lab CartPole nhẹ.

## 7. Giới hạn kiểm thử

Bộ lab được kiểm tra cú pháp toàn bộ. Các bài NumPy đã chạy trong môi trường đóng gói. Môi trường đóng gói không cài TensorFlow hoặc Gymnasium, nên không thể xác nhận training CartPole/LunarLander ở đây. Hãy cài các dependency ở trên và kiểm tra từng lab trong môi trường của bạn.
