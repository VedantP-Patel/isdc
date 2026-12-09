#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <std_msgs/msg/float64.hpp>
#include <sensor_msgs/msg/temperature.hpp>
#include <mavros_msgs/srv/command_long.hpp>

class TelemetryAdapterNode : public rclcpp::Node {
public:
    TelemetryAdapterNode() : Node("telemetry_adapter_node"), ground_z_(0.145) {
        // Subscribe to Gazebo odometry
        odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
            "/drone/odometry", 10,
            std::bind(&TelemetryAdapterNode::odom_callback, this, std::placeholders::_1));

        // Publish relative altitude in meters for MAVROS / mission nodes
        rel_alt_pub_ = this->create_publisher<std_msgs::msg::Float64>(
            "/mavros/global_position/rel_alt", 10);

        // Publish atmospheric temperature
        temp_pub_ = this->create_publisher<sensor_msgs::msg::Temperature>(
            "/sensor/temperature", 10);

        // Service for MAVLink command long (payload / servo triggers)
        command_service_ = this->create_service<mavros_msgs::srv::CommandLong>(
            "/mavros/cmd/command",
            std::bind(&TelemetryAdapterNode::handle_command, this,
                      std::placeholders::_1, std::placeholders::_2));

        RCLCPP_INFO(this->get_logger(), "Drone Telemetry Adapter Node Initialized.");
    }

private:
    void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg) {
        double current_z = msg->pose.pose.position.z;
        double rel_alt = current_z - ground_z_;
        if (rel_alt < 0.0) rel_alt = 0.0;

        // Publish relative altitude
        auto alt_msg = std_msgs::msg::Float64();
        alt_msg.data = rel_alt;
        rel_alt_pub_->publish(alt_msg);

        // Publish temperature based on standard atmosphere lapse rate (approx. 22.0 C at sea level)
        auto temp_msg = sensor_msgs::msg::Temperature();
        temp_msg.header.stamp = msg->header.stamp;
        temp_msg.header.frame_id = "base_link";
        temp_msg.temperature = 22.0 - (rel_alt * 0.0065); // Celsius
        temp_msg.variance = 0.01;
        temp_pub_->publish(temp_msg);
    }

    void handle_command(
        const std::shared_ptr<mavros_msgs::srv::CommandLong::Request> request,
        std::shared_ptr<mavros_msgs::srv::CommandLong::Response> response) {
        RCLCPP_INFO(this->get_logger(),
                    "Received MAVLink command: %u (param1: %.1f, param2: %.1f)",
                    request->command, request->param1, request->param2);

        if (request->command == 183) { // MAV_CMD_DO_SET_SERVO
            RCLCPP_INFO(this->get_logger(),
                        "Gripper Servo Triggered on Pin %.0f with PWM %.0f -> Payload Released!",
                        request->param1, request->param2);
        }

        response->success = true;
        response->result = 0; // MAV_RESULT_ACCEPTED
    }

    double ground_z_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr rel_alt_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Temperature>::SharedPtr temp_pub_;
    rclcpp::Service<mavros_msgs::srv::CommandLong>::SharedPtr command_service_;
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<TelemetryAdapterNode>());
    rclcpp::shutdown();
    return 0;
}
