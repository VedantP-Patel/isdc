#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <sensor_msgs/msg/temperature.hpp>
#include <sensor_msgs/msg/fluid_pressure.hpp>
#include <std_msgs/msg/float64.hpp>
#include <mavros_msgs/srv/command_long.hpp>

class ScienceMissionNode : public rclcpp::Node {
public:
    ScienceMissionNode() : Node("science_mission_node"), current_alt_ft_(0.0) {
        // QoS profile configured for sensor data reliability 
        rclcpp::QoS qos_sensor = rclcpp::SensorDataQoS();

        gps_sub_ = this->create_subscription<sensor_msgs::msg::NavSatFix>(
            "/mavros/global_position/global", qos_sensor,
            std::bind(&ScienceMissionNode::gps_callback, this, std::placeholders::_1));

        alt_sub_ = this->create_subscription<std_msgs::msg::Float64>(
            "/mavros/global_position/rel_alt", qos_sensor,
            std::bind(&ScienceMissionNode::alt_callback, this, std::placeholders::_1));

        temp_sub_ = this->create_subscription<sensor_msgs::msg::Temperature>(
            "/sensor/temperature", qos_sensor,
            std::bind(&ScienceMissionNode::temp_callback, this, std::placeholders::_1));

        press_sub_ = this->create_subscription<sensor_msgs::msg::FluidPressure>(
            "/sensor/pressure", qos_sensor,
            std::bind(&ScienceMissionNode::press_callback, this, std::placeholders::_1));

        payload_client_ = this->create_client<mavros_msgs::srv::CommandLong>("/mavros/cmd/command");

        RCLCPP_INFO(this->get_logger(), "ISDC 2027 Science Mission Node Initialized.");
    }

    // Trigger this function via an RC channel interrupt or a mapped ROS service
    void deploy_sensor() {
        auto request = std::make_shared<mavros_msgs::srv::CommandLong::Request>();
        request->command = 183; // MAV_CMD_DO_SET_SERVO
        request->param1 = 9.0;  // Pixhawk servo channel for gripper
        request->param2 = 2000.0; // PWM target to release the AA battery payload

        RCLCPP_INFO(this->get_logger(), "Deploying atmospheric sensor...");
        payload_client_->async_send_request(request);
    }

private:
    void alt_callback(const std_msgs::msg::Float64::SharedPtr msg) {
        current_alt_ft_ = msg->data * 3.28084;
        if (current_alt_ft_ > 25.0) {
            RCLCPP_WARN(this->get_logger(), "ALTITUDE VIOLATION: %.2f ft. Max allowed is 25 ft AGL.", current_alt_ft_);
        }
    }

    void gps_callback(const sensor_msgs::msg::NavSatFix::SharedPtr msg) {
        current_lat_ = msg->latitude;
        current_lon_ = msg->longitude;
    }

    void temp_callback(const sensor_msgs::msg::Temperature::SharedPtr msg) {
        if (current_alt_ft_ >= 9.0 && current_alt_ft_ <= 21.0) {
            RCLCPP_INFO(this->get_logger(), "Atmospheric Data - Temp: %.2f C at %.1f ft", msg->temperature, current_alt_ft_);
        }
    }

    void press_callback(const sensor_msgs::msg::FluidPressure::SharedPtr msg) {
        if (current_alt_ft_ >= 9.0 && current_alt_ft_ <= 21.0) {
            RCLCPP_INFO(this->get_logger(), "Atmospheric Data - Pressure: %.2f Pa at %.1f ft", msg->fluid_pressure, current_alt_ft_);
        }
    }

    rclcpp::Subscription<sensor_msgs::msg::NavSatFix>::SharedPtr gps_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr alt_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Temperature>::SharedPtr temp_sub_;
    rclcpp::Subscription<sensor_msgs::msg::FluidPressure>::SharedPtr press_sub_;
    rclcpp::Client<mavros_msgs::srv::CommandLong>::SharedPtr payload_client_;

    double current_alt_ft_;
    double current_lat_;
    double current_lon_;
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<ScienceMissionNode>());
    rclcpp::shutdown();
    return 0;
}