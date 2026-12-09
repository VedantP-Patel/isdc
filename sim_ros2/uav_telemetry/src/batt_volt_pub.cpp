#include <chrono>
#include <memory>
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/float32.hpp"

using namespace std::chrono_literals;

class VoltagePublisher : public rclcpp::Node {
private:
  void timer_callback() {
    auto message = std_msgs::msg::Float32();
    voltage_ -= 0.1f; 
    message.data = voltage_;
    RCLCPP_INFO(this->get_logger(), "Battery: %.2f V", message.data);
    publisher_->publish(message);
  }
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr publisher_;
  float voltage_;

public:
  VoltagePublisher() : Node("voltage_publisher"), voltage_(16.8f) {
    publisher_ = this->create_publisher<std_msgs::msg::Float32>("fake_battery_voltage", 1);
    timer_ = this->create_wall_timer(
      500ms, std::bind(&VoltagePublisher::timer_callback, this));
  }
};

int main(int argc, char * argv[]) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<VoltagePublisher>());
  rclcpp::shutdown();
  return 0;
}