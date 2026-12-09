#include <memory>
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"

// std::placeholders::_1 allows the callback to receive the incoming message data
using std::placeholders::_1;

class AltitudeSubscriber : public rclcpp::Node {
public:
  AltitudeSubscriber() : Node("altitude_subscriber") {
    // Configure the RX pin: listen to "fake_altitude" and trigger topic_callback when data arrives
    subscription_ = this->create_subscription<std_msgs::msg::String>(
      "fake_altitude", 10, std::bind(&AltitudeSubscriber::topic_callback, this, _1));
  }

private:
  // The RX hardware interrupt function
  void topic_callback(const std_msgs::msg::String::SharedPtr msg) const {
    RCLCPP_INFO(this->get_logger(), "I heard: '%s'", msg->data.c_str());
  }
  
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr subscription_;
};

int main(int argc, char * argv[]) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<AltitudeSubscriber>());
  rclcpp::shutdown();
  return 0;
}