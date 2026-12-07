// Adapted from HoloSoma r1_realtime_bridge.cpp (Apache-2.0).
// HoloMotion changes: latched operator stop, policy-command timeout, source-age guard.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

using unitree::robot::ChannelFactory;
using unitree::robot::ChannelPublisher;
using unitree::robot::ChannelPublisherPtr;
using unitree::robot::ChannelSubscriber;
using unitree::robot::ChannelSubscriberPtr;
using unitree_hg::msg::dds_::LowCmd_;
using unitree_hg::msg::dds_::LowState_;

namespace {

constexpr std::size_t kDofs = 26;
constexpr uint32_t kCommandMagic = 0x43423152U;  // bytes: R1BC
constexpr uint32_t kStateMagic = 0x53543152U;    // bytes: R1TS
constexpr uint16_t kProtocolVersion = 1;
constexpr uint32_t kStateAvailable = 1U << 0;
constexpr uint32_t kPublisherPrepared = 1U << 1;
constexpr uint32_t kControlEnabled = 1U << 2;
constexpr uint32_t kCommandTimedOut = 1U << 3;

constexpr std::array<int, kDofs> kJointSlots = {
    0, 1, 2, 3, 4, 5,
    6, 7, 8, 9, 10, 11,
    12, 13,
    15, 16, 17, 18, 19,
    22, 23, 24, 25, 26,
    29, 30,
};

enum class CommandType : uint16_t {
  kPrepare = 1,
  kEnable = 2,
  kSetCommand = 3,
  kDisable = 4,
  kShutdown = 5,
  kHeartbeat = 6,
  kSyntheticRemote = 7,  // Accepted only by --self-test; never touches DDS.
};

#pragma pack(push, 1)
struct CommandPacket {
  uint32_t magic = kCommandMagic;
  uint16_t version = kProtocolVersion;
  uint16_t type = 0;
  uint64_t sequence = 0;
  uint64_t sent_ns = 0;
  uint32_t phase = 0;
  uint32_t reserved = 0;
  float blend_duration_s = 0.0F;
  float max_target_error_rad = 1.0F;
  std::array<float, kDofs> q{};
  std::array<float, kDofs> dq{};
  std::array<float, kDofs> tau{};
  std::array<float, kDofs> kp{};
  std::array<float, kDofs> kd{};
  std::array<float, kDofs> lower{};
  std::array<float, kDofs> upper{};
  std::array<float, kDofs> effort{};
};

struct StatePacket {
  uint32_t magic = kStateMagic;
  uint16_t version = kProtocolVersion;
  uint16_t type = 1;
  uint64_t sequence = 0;
  uint64_t arrival_ns = 0;
  uint64_t unwrapped_tick_ms = 0;
  uint64_t write_count = 0;
  uint32_t tick = 0;
  uint32_t rejected_nonforward = 0;
  uint32_t crc_errors = 0;
  uint32_t writer_deadline_misses = 0;
  uint32_t flags = 0;
  uint8_t mode_machine = 0;
  uint8_t mode_pr = 0;
  uint16_t reserved = 0;
  float relative_source_age_ms = 0.0F;
  float writer_max_lateness_ms = 0.0F;
  std::array<float, kDofs> q{};
  std::array<float, kDofs> dq{};
  std::array<float, kDofs> tau_est{};
  std::array<float, 4> quaternion{};
  std::array<float, 3> gyroscope{};
  std::array<float, 3> accelerometer{};
  std::array<uint8_t, 40> wireless_remote{};
  std::array<float, kDofs> cmd_q{};
  std::array<float, kDofs> cmd_dq{};
  std::array<float, kDofs> cmd_tau{};
  std::array<float, kDofs> cmd_kp{};
  std::array<float, kDofs> cmd_kd{};
  std::array<float, kDofs> expected_torque{};
};
#pragma pack(pop)

static_assert(sizeof(CommandPacket) == 872, "unexpected command packet size");
static_assert(sizeof(StatePacket) == 1088, "unexpected state packet size");

uint64_t SteadyNowNs() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count());
}

uint64_t AgeNs(uint64_t now, uint64_t then) {
  // Producer threads may timestamp a sample after the writer captured now.
  return now > then ? now - then : 0;
}

uint32_t Crc32Core(uint32_t* ptr, uint32_t len) {
  uint32_t crc = 0xFFFFFFFFU;
  constexpr uint32_t polynomial = 0x04c11db7U;
  for (uint32_t i = 0; i < len; ++i) {
    uint32_t xbit = 1U << 31;
    const uint32_t data = ptr[i];
    for (uint32_t bit = 0; bit < 32; ++bit) {
      if ((crc & 0x80000000U) != 0U) {
        crc = (crc << 1) ^ polynomial;
      } else {
        crc <<= 1;
      }
      if ((data & xbit) != 0U) crc ^= polynomial;
      xbit >>= 1;
    }
  }
  return crc;
}

struct PlainState {
  uint64_t sequence = 0;
  uint64_t arrival_ns = 0;
  uint64_t unwrapped_tick_ms = 0;
  uint32_t tick = 0;
  uint8_t mode_machine = 0;
  uint8_t mode_pr = 0;
  float relative_source_age_ms = 0.0F;
  std::array<float, kDofs> q{};
  std::array<float, kDofs> dq{};
  std::array<float, kDofs> tau_est{};
  std::array<float, 4> quaternion{};
  std::array<float, 3> gyroscope{};
  std::array<float, 3> accelerometer{};
  std::array<uint8_t, 40> wireless_remote{};
};

struct ProjectedCommand {
  std::array<float, kDofs> q{};
  std::array<float, kDofs> dq{};
  std::array<float, kDofs> tau{};
  std::array<float, kDofs> kp{};
  std::array<float, kDofs> kd{};
  std::array<float, kDofs> expected_torque{};
};

std::atomic<bool>* g_running = nullptr;
void SignalHandler(int) {
  if (g_running != nullptr) g_running->store(false);
}

class R1RealtimeBridge {
 public:
  R1RealtimeBridge(
      std::string network_interface,
      int domain_id,
      int command_port,
      int state_port,
      double writer_rate_hz,
      double state_rate_hz,
      double command_timeout_s,
      bool self_test)
      : network_interface_(std::move(network_interface)),
        domain_id_(domain_id),
        command_port_(command_port),
        state_port_(state_port),
        writer_period_ns_(static_cast<uint64_t>(1e9 / writer_rate_hz)),
        state_period_ns_(static_cast<uint64_t>(1e9 / state_rate_hz)),
        command_timeout_ns_(static_cast<uint64_t>(command_timeout_s * 1e9)),
        self_test_(self_test) {
    if (writer_period_ns_ == 0 || state_period_ns_ == 0 || command_timeout_ns_ == 0) {
      throw std::invalid_argument("rates and timeout must be positive");
    }
    InitSockets();
    if (!self_test_) {
      ChannelFactory::Instance()->Init(domain_id_, network_interface_);
      subscriber_.reset(new ChannelSubscriber<LowState_>("rt/lowstate"));
      subscriber_->InitChannel(
          std::bind(&R1RealtimeBridge::LowStateHandler, this, std::placeholders::_1), 1);
    }
    last_contact_ns_.store(SteadyNowNs());
  }

  ~R1RealtimeBridge() {
    Stop();
    if (command_socket_ >= 0) close(command_socket_);
    if (state_socket_ >= 0) close(state_socket_);
  }

  void Run() {
    g_running = &running_;
    std::signal(SIGINT, SignalHandler);
    std::signal(SIGTERM, SignalHandler);
    command_thread_ = std::thread(&R1RealtimeBridge::CommandLoop, this);
    writer_thread_ = std::thread(&R1RealtimeBridge::WriterLoop, this);
    state_thread_ = std::thread(&R1RealtimeBridge::StateLoop, this);
    if (self_test_) synthetic_thread_ = std::thread(&R1RealtimeBridge::SyntheticStateLoop, this);

    std::cout << "R1 realtime bridge ready: command_port=" << command_port_
              << " state_port=" << state_port_
              << " command_packet=" << sizeof(CommandPacket)
              << " state_packet=" << sizeof(StatePacket)
              << " self_test=" << self_test_ << std::endl;
    while (running_.load()) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    Stop();
  }

 private:
  void Stop() {
    if (stopped_.exchange(true)) return;
    running_.store(false);
    if (command_thread_.joinable()) command_thread_.join();
    if (state_thread_.joinable()) state_thread_.join();
    if (synthetic_thread_.joinable()) synthetic_thread_.join();
    if (writer_thread_.joinable()) writer_thread_.join();
  }

  void InitSockets() {
    command_socket_ = socket(AF_INET, SOCK_DGRAM, 0);
    state_socket_ = socket(AF_INET, SOCK_DGRAM, 0);
    if (command_socket_ < 0 || state_socket_ < 0) throw std::runtime_error("socket() failed");
    int reuse = 1;
    setsockopt(command_socket_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    sockaddr_in command_address{};
    command_address.sin_family = AF_INET;
    command_address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    command_address.sin_port = htons(command_port_);
    if (bind(command_socket_, reinterpret_cast<sockaddr*>(&command_address), sizeof(command_address)) < 0) {
      throw std::runtime_error("failed to bind command socket");
    }
    const int flags = fcntl(command_socket_, F_GETFL, 0);
    fcntl(command_socket_, F_SETFL, flags | O_NONBLOCK);
    state_address_.sin_family = AF_INET;
    state_address_.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    state_address_.sin_port = htons(state_port_);
  }

  void PreparePublisher() {
    std::lock_guard<std::mutex> lock(publisher_mutex_);
    if (publisher_prepared_.load()) return;
    if (!self_test_) {
      publisher_.reset(new ChannelPublisher<LowCmd_>("rt/lowcmd"));
      publisher_->InitChannel();
    }
    publisher_prepared_.store(true);
  }

  void LowStateHandler(const void* raw) {
    const auto* message = static_cast<const LowState_*>(raw);
    LowState_ copy = *message;
    if (copy.crc() != Crc32Core(reinterpret_cast<uint32_t*>(&copy),
                                (sizeof(LowState_) >> 2U) - 1U)) {
      crc_errors_.fetch_add(1);
      return;
    }
    for (const int slot : kJointSlots) {
      const auto& motor = copy.motor_state().at(slot);
      if (!std::isfinite(motor.q()) || !std::isfinite(motor.dq()) ||
          !std::isfinite(motor.tau_est())) {
        if (invalid_states_.fetch_add(1) == 0) std::cerr << "Invalid LowState joint values; sample rejected" << std::endl;
        return;
      }
    }

    const uint64_t now_ns = SteadyNowNs();
    const uint32_t tick = copy.tick();
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (has_state_) {
      const uint32_t delta = tick - last_raw_tick_;
      if (delta == 0U || delta > 0x7FFFFFFFU) {
        if (now_ns - state_.arrival_ns <= 1'000'000'000ULL) {
          rejected_nonforward_.fetch_add(1);
          return;
        }
        // A long interruption followed by a backwards tick indicates a robot
        // reboot. Establish a new source-clock epoch instead of rejecting it forever.
        unwrapped_tick_ms_ = tick;
        minimum_clock_offset_ms_ = std::numeric_limits<double>::infinity();
      } else {
        unwrapped_tick_ms_ += delta;
      }
    } else {
      unwrapped_tick_ms_ = tick;
    }

    const double arrival_ms = static_cast<double>(now_ns) / 1e6;
    const double offset_ms = arrival_ms - static_cast<double>(unwrapped_tick_ms_);
    minimum_clock_offset_ms_ = std::min(minimum_clock_offset_ms_, offset_ms);
    const double relative_age_ms = std::max(0.0, offset_ms - minimum_clock_offset_ms_);

    state_.sequence += 1;
    state_.arrival_ns = now_ns;
    state_.unwrapped_tick_ms = unwrapped_tick_ms_;
    state_.tick = tick;
    state_.mode_machine = copy.mode_machine();
    state_.mode_pr = copy.mode_pr();
    state_.relative_source_age_ms = static_cast<float>(relative_age_ms);
    for (std::size_t i = 0; i < kDofs; ++i) {
      const auto& motor = copy.motor_state().at(kJointSlots[i]);
      state_.q[i] = motor.q();
      state_.dq[i] = motor.dq();
      state_.tau_est[i] = motor.tau_est();
    }
    state_.quaternion = copy.imu_state().quaternion();
    state_.gyroscope = copy.imu_state().gyroscope();
    state_.accelerometer = copy.imu_state().accelerometer();
    state_.wireless_remote = copy.wireless_remote();
    last_raw_tick_ = tick;
    has_state_ = true;
  }

  void SyntheticStateLoop() {
    auto next = std::chrono::steady_clock::now();
    uint32_t tick = 0;
    while (running_.load()) {
      next += std::chrono::milliseconds(2);
      const uint64_t now_ns = SteadyNowNs();
      {
        std::lock_guard<std::mutex> lock(state_mutex_);
        state_.sequence += 1;
        state_.arrival_ns = now_ns;
        state_.unwrapped_tick_ms = tick;
        state_.tick = tick;
        state_.mode_machine = 1;
        state_.mode_pr = 0;
        state_.relative_source_age_ms = 0.0F;
        state_.quaternion = {1.0F, 0.0F, 0.0F, 0.0F};
        has_state_ = true;
      }
      tick += 2;
      std::this_thread::sleep_until(next);
    }
  }

  bool SnapshotState(PlainState& output) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (!has_state_) return false;
    output = state_;
    return true;
  }

  void CommandLoop() {
    while (running_.load()) {
      CommandPacket packet{};
      const ssize_t bytes = recvfrom(command_socket_, &packet, sizeof(packet), 0, nullptr, nullptr);
      if (bytes < 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        continue;
      }
      if (bytes != static_cast<ssize_t>(sizeof(packet)) || packet.magic != kCommandMagic ||
          packet.version != kProtocolVersion || packet.sequence <= last_command_sequence_) {
        continue;
      }
      last_command_sequence_ = packet.sequence;
      const uint64_t received_ns = SteadyNowNs();
      last_contact_ns_.store(received_ns);
      const auto type = static_cast<CommandType>(packet.type);
      if ((type == CommandType::kSetCommand || type == CommandType::kEnable) &&
          (packet.sent_ns > received_ns || received_ns - packet.sent_ns > 100'000'000ULL)) {
        if (control_enabled_.load()) stop_latched_.store(true);
        continue;
      }
      if (type == CommandType::kSetCommand || type == CommandType::kEnable) {
        bool valid = std::isfinite(packet.max_target_error_rad) && packet.max_target_error_rad > 0;
        for (std::size_t i = 0; i < kDofs; ++i) {
          valid = valid && std::isfinite(packet.q[i]) && std::isfinite(packet.dq[i]) &&
              std::isfinite(packet.tau[i]) && std::isfinite(packet.kp[i]) &&
              std::isfinite(packet.kd[i]) && std::isfinite(packet.lower[i]) &&
              std::isfinite(packet.upper[i]) && std::isfinite(packet.effort[i]) &&
              packet.kp[i] >= 0 && packet.kd[i] >= 0 && packet.effort[i] > 0 &&
              packet.lower[i] < packet.upper[i];
        }
        if (!valid) { stop_latched_.store(true); continue; }
      }
      if (type == CommandType::kPrepare) {
        PreparePublisher();
      } else if (type == CommandType::kEnable) {
        if (stop_latched_.load()) continue;
        PreparePublisher();
        UpdateCommand(packet);
        command_timed_out_.store(false);
        control_enabled_.store(true);
      } else if (type == CommandType::kSetCommand) {
        if (control_enabled_.load()) UpdateCommand(packet);
      } else if (type == CommandType::kDisable) {
        control_enabled_.store(false);
      } else if (type == CommandType::kShutdown) {
        running_.store(false);
      } else if (type == CommandType::kSyntheticRemote && self_test_) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        state_.wireless_remote[2] = static_cast<uint8_t>(packet.phase & 255U);
        state_.wireless_remote[3] = static_cast<uint8_t>((packet.phase >> 8U) & 255U);
      }
    }
  }

  void UpdateCommand(const CommandPacket& packet) {
    std::lock_guard<std::mutex> lock(command_mutex_);
    last_policy_command_ns_.store(SteadyNowNs());
    if (packet.phase == 1U && command_.phase == 0U && packet.blend_duration_s > 0.0F) {
      blend_origin_ = command_;
      blend_started_ns_ = SteadyNowNs();
      blend_duration_s_ = packet.blend_duration_s;
      blend_active_ = true;
    }
    command_ = packet;
  }

  CommandPacket BlendedCommand(uint64_t now_ns) {
    std::lock_guard<std::mutex> lock(command_mutex_);
    CommandPacket output = command_;
    if (!blend_active_) return output;
    const double elapsed_s = static_cast<double>(now_ns - blend_started_ns_) / 1e9;
    const double linear = std::clamp(elapsed_s / std::max(1e-6, static_cast<double>(blend_duration_s_)), 0.0, 1.0);
    const double alpha = linear * linear * linear * (linear * (linear * 6.0 - 15.0) + 10.0);
    auto blend = [alpha](float a, float b) {
      return static_cast<float>((1.0 - alpha) * static_cast<double>(a) + alpha * static_cast<double>(b));
    };
    for (std::size_t i = 0; i < kDofs; ++i) {
      output.q[i] = blend(blend_origin_.q[i], command_.q[i]);
      output.dq[i] = blend(blend_origin_.dq[i], command_.dq[i]);
      output.tau[i] = blend(blend_origin_.tau[i], command_.tau[i]);
      output.kp[i] = blend(blend_origin_.kp[i], command_.kp[i]);
      output.kd[i] = blend(blend_origin_.kd[i], command_.kd[i]);
    }
    if (linear >= 1.0) blend_active_ = false;
    return output;
  }

  ProjectedCommand Project(const PlainState& state, const CommandPacket& command, bool damping) {
    ProjectedCommand output{};
    for (std::size_t i = 0; i < kDofs; ++i) {
      const float desired_q = damping ? state.q[i] : command.q[i];
      const float desired_dq = damping ? 0.0F : command.dq[i];
      const float desired_tau = damping ? 0.0F : command.tau[i];
      const float kp = damping ? 0.0F : command.kp[i];
      const float kd = command.kd[i];
      const float requested = desired_tau + kp * (desired_q - state.q[i]) + kd * (desired_dq - state.dq[i]);
      const float effort = std::max(0.0F, command.effort[i]);
      const float clipped = std::clamp(requested, -effort, effort);
      const float error = std::max(0.0F, command.max_target_error_rad);
      float bounded_q = std::clamp(desired_q, command.lower[i], command.upper[i]);
      bounded_q = std::clamp(bounded_q, state.q[i] - error, state.q[i] + error);
      bounded_q = std::clamp(bounded_q, command.lower[i], command.upper[i]);
      output.q[i] = bounded_q;
      output.dq[i] = desired_dq;
      output.kp[i] = kp;
      output.kd[i] = kd;
      output.tau[i] = clipped - kp * (bounded_q - state.q[i]) - kd * (desired_dq - state.dq[i]);
      output.expected_torque[i] = clipped;
    }
    return output;
  }

  void WriterLoop() {
    auto next = std::chrono::steady_clock::now();
    while (running_.load()) {
      next += std::chrono::nanoseconds(writer_period_ns_);
      const uint64_t now_ns = SteadyNowNs();
      PlainState state;
      if (control_enabled_.load() && publisher_prepared_.load() && SnapshotState(state)) {
        const bool stale_state = AgeNs(now_ns, state.arrival_ns) > 100'000'000ULL ||
                                 state.relative_source_age_ms > 30.0F;
        const bool timed_out = AgeNs(now_ns, last_contact_ns_.load()) > command_timeout_ns_;
        const CommandPacket command = BlendedCommand(now_ns);
        const bool policy_stale = command.phase == 1U &&
            AgeNs(now_ns, last_policy_command_ns_.load()) > 200'000'000ULL;
        const uint16_t keys = static_cast<uint16_t>(state.wireless_remote[2]) |
                              (static_cast<uint16_t>(state.wireless_remote[3]) << 8U);
        const bool operator_stop = (keys & 512U) || (keys & 8U) || ((keys & 3U) == 3U);
        if (timed_out || stale_state || policy_stale || operator_stop) stop_latched_.store(true);
        const bool damping = stop_latched_.load();
        command_timed_out_.store(damping);
        const ProjectedCommand projected = Project(state, command, damping);
        if (!self_test_) {
          LowCmd_ low_command;
          low_command.mode_pr() = 0;
          low_command.mode_machine() = state.mode_machine;
          for (std::size_t i = 0; i < kDofs; ++i) {
            auto& motor = low_command.motor_cmd().at(kJointSlots[i]);
            motor.mode() = 1;
            motor.q() = projected.q[i];
            motor.dq() = projected.dq[i];
            motor.tau() = projected.tau[i];
            motor.kp() = projected.kp[i];
            motor.kd() = projected.kd[i];
          }
          low_command.crc() = Crc32Core(reinterpret_cast<uint32_t*>(&low_command),
                                        (sizeof(LowCmd_) >> 2U) - 1U);
          publisher_->Write(low_command);
        }
        {
          std::lock_guard<std::mutex> lock(output_mutex_);
          projected_command_ = projected;
        }
        write_count_.fetch_add(1);
        last_write_ns_.store(now_ns);
      }

      const auto now = std::chrono::steady_clock::now();
      if (now > next) {
        const uint64_t late_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now - next).count());
        writer_deadline_misses_.fetch_add(1);
        uint64_t previous = writer_max_lateness_ns_.load();
        while (previous < late_ns && !writer_max_lateness_ns_.compare_exchange_weak(previous, late_ns)) {}
        if (late_ns > writer_period_ns_) next = now;
      }
      std::this_thread::sleep_until(next);
    }
  }

  void StateLoop() {
    auto next = std::chrono::steady_clock::now();
    uint64_t tx_sequence = 0;
    while (running_.load()) {
      next += std::chrono::nanoseconds(state_period_ns_);
      PlainState state;
      if (SnapshotState(state)) {
        StatePacket packet{};
        packet.sequence = ++tx_sequence;
        packet.arrival_ns = state.arrival_ns;
        packet.unwrapped_tick_ms = state.unwrapped_tick_ms;
        packet.write_count = write_count_.load();
        packet.tick = state.tick;
        packet.rejected_nonforward = rejected_nonforward_.load();
        packet.crc_errors = crc_errors_.load();
        packet.writer_deadline_misses = writer_deadline_misses_.load();
        packet.flags = kStateAvailable;
        if (publisher_prepared_.load()) packet.flags |= kPublisherPrepared;
        if (control_enabled_.load()) packet.flags |= kControlEnabled;
        if (command_timed_out_.load()) packet.flags |= kCommandTimedOut;
        packet.mode_machine = state.mode_machine;
        packet.mode_pr = state.mode_pr;
        // Preserve the fixed packet ABI: the previously unused 16-bit field
        // carries the accepted LowState callback counter modulo 2^16.
        packet.reserved = static_cast<uint16_t>(state.sequence & 0xFFFFULL);
        packet.relative_source_age_ms = state.relative_source_age_ms;
        packet.writer_max_lateness_ms = static_cast<float>(writer_max_lateness_ns_.load() / 1e6);
        packet.q = state.q;
        packet.dq = state.dq;
        packet.tau_est = state.tau_est;
        packet.quaternion = state.quaternion;
        packet.gyroscope = state.gyroscope;
        packet.accelerometer = state.accelerometer;
        packet.wireless_remote = state.wireless_remote;
        {
          std::lock_guard<std::mutex> lock(output_mutex_);
          packet.cmd_q = projected_command_.q;
          packet.cmd_dq = projected_command_.dq;
          packet.cmd_tau = projected_command_.tau;
          packet.cmd_kp = projected_command_.kp;
          packet.cmd_kd = projected_command_.kd;
          packet.expected_torque = projected_command_.expected_torque;
        }
        sendto(state_socket_, &packet, sizeof(packet), 0,
               reinterpret_cast<sockaddr*>(&state_address_), sizeof(state_address_));
      }
      std::this_thread::sleep_until(next);
    }
  }

  std::string network_interface_;
  int domain_id_ = 0;
  int command_port_ = 0;
  int state_port_ = 0;
  uint64_t writer_period_ns_ = 0;
  uint64_t state_period_ns_ = 0;
  uint64_t command_timeout_ns_ = 0;
  bool self_test_ = false;

  std::atomic<bool> running_{true};
  std::atomic<bool> stopped_{false};
  std::atomic<bool> publisher_prepared_{false};
  std::atomic<bool> control_enabled_{false};
  std::atomic<bool> command_timed_out_{false};
  std::atomic<bool> stop_latched_{false};
  std::atomic<uint64_t> last_policy_command_ns_{0};
  std::atomic<uint64_t> last_contact_ns_{0};
  std::atomic<uint64_t> write_count_{0};
  std::atomic<uint64_t> last_write_ns_{0};
  std::atomic<uint32_t> rejected_nonforward_{0};
  std::atomic<uint32_t> crc_errors_{0};
  std::atomic<uint32_t> invalid_states_{0};
  std::atomic<uint32_t> writer_deadline_misses_{0};
  std::atomic<uint64_t> writer_max_lateness_ns_{0};

  int command_socket_ = -1;
  int state_socket_ = -1;
  sockaddr_in state_address_{};

  std::mutex state_mutex_;
  PlainState state_{};
  bool has_state_ = false;
  uint32_t last_raw_tick_ = 0;
  uint64_t unwrapped_tick_ms_ = 0;
  double minimum_clock_offset_ms_ = std::numeric_limits<double>::infinity();

  std::mutex command_mutex_;
  CommandPacket command_{};
  CommandPacket blend_origin_{};
  uint64_t blend_started_ns_ = 0;
  float blend_duration_s_ = 0.0F;
  bool blend_active_ = false;
  uint64_t last_command_sequence_ = 0;

  std::mutex output_mutex_;
  ProjectedCommand projected_command_{};
  std::mutex publisher_mutex_;
  ChannelPublisherPtr<LowCmd_> publisher_;
  ChannelSubscriberPtr<LowState_> subscriber_;

  std::thread command_thread_;
  std::thread writer_thread_;
  std::thread state_thread_;
  std::thread synthetic_thread_;
};

struct Options {
  std::string interface = "eth10";
  int domain = 0;
  int command_port = 15000;
  int state_port = 15001;
  double writer_rate = 500.0;
  double state_rate = 200.0;
  double command_timeout = 2.0;
  bool self_test = false;
};

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&](const char* name) -> std::string {
      if (++i >= argc) throw std::invalid_argument(std::string("missing value for ") + name);
      return argv[i];
    };
    if (arg == "--interface") options.interface = value("--interface");
    else if (arg == "--domain") options.domain = std::stoi(value("--domain"));
    else if (arg == "--command-port") options.command_port = std::stoi(value("--command-port"));
    else if (arg == "--state-port") options.state_port = std::stoi(value("--state-port"));
    else if (arg == "--writer-rate") options.writer_rate = std::stod(value("--writer-rate"));
    else if (arg == "--state-rate") options.state_rate = std::stod(value("--state-rate"));
    else if (arg == "--command-timeout") options.command_timeout = std::stod(value("--command-timeout"));
    else if (arg == "--self-test") options.self_test = true;
    else throw std::invalid_argument("unknown option: " + arg);
  }
  return options;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = ParseOptions(argc, argv);
    R1RealtimeBridge bridge(
        options.interface, options.domain, options.command_port, options.state_port,
        options.writer_rate, options.state_rate, options.command_timeout, options.self_test);
    bridge.Run();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "R1 realtime bridge fatal: " << error.what() << std::endl;
    return 1;
  }
}
