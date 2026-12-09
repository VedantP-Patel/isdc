#include <memory>
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float32.hpp"

// std::placeholders::_1 allows the callback to receive the incoming message data
using std::placeholders::_1;

class VoltageSubscriber : public rclcpp::Node {
private:
  // The RX hardware interrupt function
  void topic_callback(const std_msgs::msg::Float32::SharedPtr msg) const {
    if (msg->data < 14.0f) {
        RCLCPP_ERROR(this->get_logger(), "CRITICAL: LOW VOLTAGE %.2f V! LANDING NOW!", msg->data);
    }
    else if (msg->data < 12.0f) {
        RCLCPP_WARN(this->get_logger(), "WARNING: LOW VOLTAGE %.2f V!", msg->data);
    } else {
      RCLCPP_INFO(this->get_logger(), "Battery: %.2f V", msg->data);
    }
  }
  
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr subscription_;

public:
  VoltageSubscriber() : Node("Voltage_subscriber") {
    // Configure the RX pin: listen to "fake_battery_voltage" and trigger topic_callback when data arrives
    subscription_ = this->create_subscription<std_msgs::msg::Float32>(
      "fake_battery_voltage", 10, std::bind(&VoltageSubscriber::topic_callback, this, _1));
  }
};

int main(int argc, char * argv[]) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<VoltageSubscriber>());
  rclcpp::shutdown();
  return 0;
}