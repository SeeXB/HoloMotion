// Official R1 mode RPCs through Unitree's C++ SDK. No LowCmd publisher.
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/r1/loco/r1_loco_client.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>

int main(int argc, char** argv) {
  try {
    std::string interface, operation;
    int domain = 0;
    float timeout = 5.0F;
    bool self_test = false;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      auto value = [&]() -> std::string {
        if (++i >= argc) throw std::invalid_argument("Missing argument value");
        return argv[i];
      };
      if (arg == "--interface") interface = value();
      else if (arg == "--domain") domain = std::stoi(value());
      else if (arg == "--timeout") timeout = std::stof(value());
      else if (arg == "--self-test") self_test = true;
      else if (arg == "stance" || arg == "check" || arg == "release" ||
               arg == "state" || arg == "select-ai" || arg == "zero-torque") operation = arg;
      else throw std::invalid_argument("Unknown argument: " + arg);
    }
    // This branch intentionally precedes every SDK object and DDS participant.
    if (self_test) {
      std::cout << "{\"status\":0,\"sdk\":\"unitree_cpp\",\"protocol_version\":3,"
                   "\"hardware_initialized\":false}" << std::endl;
      return 0;
    }
    if (interface.empty() || operation.empty() || timeout <= 0) {
      throw std::invalid_argument("Require --interface and stance/check/release/state/select-ai/zero-torque");
    }
    unitree::robot::ChannelFactory::Instance()->Init(domain, interface);
    int32_t status;
    int fsm_id = -1;
    std::string form, name;
    if (operation == "stance" || operation == "state" || operation == "zero-torque") {
      unitree::robot::r1::LocoClient client;
      client.SetTimeout(timeout);
      client.Init();
      if (operation == "state") status = client.GetFsmId(fsm_id);
      else if (operation == "zero-torque") status = client.ZeroTorque();
      else status = client.SetFsmId(4);
    } else {
      unitree::robot::b2::MotionSwitcherClient client;
      client.SetTimeout(timeout);
      client.Init();
      if (operation == "check") status = client.CheckMode(form, name);
      else if (operation == "select-ai") status = client.SelectMode("ai");
      else status = client.ReleaseMode();
    }
    std::cout << "{\"status\":" << status << ",\"operation\":" << std::quoted(operation)
              << ",\"form\":" << std::quoted(form) << ",\"name\":" << std::quoted(name)
              << ",\"fsm_id\":" << fsm_id << "}" << std::endl;
    return status == 0 ? 0 : 2;
  } catch (const std::exception& error) {
    std::cerr << "R1 C++ mode RPC failed: " << error.what() << std::endl;
    return 1;
  }
}
