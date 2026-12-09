#include <chrono>
#include <memory>
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"

using namespace std::chrono_literals;
namespace chrono = std::chrono;

class locationPublisher : public rclcpp::Node {
private:
  void timer_callback() {
    auto message = std_msgs::msg::String();
    loc_long -= 0.1f; 
    loc_lat -= 0.2f;
    message.data = "longitude : " + std::to_string(loc_long) + " latitude: " + std::to_string(loc_lat) + " time: " + std::to_string((chrono::system_clock::now() - start_time).count());
    RCLCPP_INFO(this->get_logger(), "%s", message.data.c_str());
    publisher_->publish(message);
  }
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher_;
  float loc_long, loc_lat;
  chrono::time_point<chrono::system_clock> start_time;

public:
  locationPublisher() : Node("location_publisher"), loc_long(10), loc_lat(12), start_time(chrono::system_clock::now()) {
    publisher_ = this->create_publisher<std_msgs::msg::String>("fake_location", 5);
    timer_ = this->create_wall_timer(
      0ms, std::bind(&locationPublisher::timer_callback, this));
  }
};

int main(int argc, char * argv[]) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<locationPublisher>());
  rclcpp::shutdown();
  return 0;
}