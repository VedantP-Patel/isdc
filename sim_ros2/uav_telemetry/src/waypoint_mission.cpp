#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <cmath>
#include <string>
#include <algorithm>

enum class MissionState {
    INIT,
    TAKEOFF_1,
    FLY_P1,
    LAND_P1,
    WAIT_P1,
    TAKEOFF_2,
    FLY_P2,
    LAND_P2,
    WAIT_P2,
    TAKEOFF_3,
    RETURN_HOME,
    FINAL_LAND,
    COMPLETE
};

class WaypointMissionNode : public rclcpp::Node {
public:
    WaypointMissionNode() : Node("waypoint_mission_node"),
        state_(MissionState::INIT),
        curr_x_(0.0), curr_y_(0.0), curr_z_(0.0), curr_yaw_(0.0),
        odom_received_(false)
    {
        // Declare configurable parameters
        this->declare_parameter<double>("p1_x", 5.0);
        this->declare_parameter<double>("p1_y", 0.0);
        this->declare_parameter<double>("p2_x", 8.0);
        this->declare_parameter<double>("p2_y", -8.0);
        this->declare_parameter<double>("home_x", 0.0);
        this->declare_parameter<double>("home_y", 0.0);
        this->declare_parameter<double>("flight_alt", 5.0);
        this->declare_parameter<double>("ground_z", 0.145);
        this->declare_parameter<double>("wait_duration", 2.0);
        this->declare_parameter<double>("max_horiz_speed", 1.2);
        this->declare_parameter<double>("climb_speed", 0.8);
        this->declare_parameter<double>("descent_speed", -0.4);

        p1_x_ = this->get_parameter("p1_x").as_double();
        p1_y_ = this->get_parameter("p1_y").as_double();
        p2_x_ = this->get_parameter("p2_x").as_double();
        p2_y_ = this->get_parameter("p2_y").as_double();
        home_x_ = this->get_parameter("home_x").as_double();
        home_y_ = this->get_parameter("home_y").as_double();
        flight_alt_ = this->get_parameter("flight_alt").as_double();
        ground_z_ = this->get_parameter("ground_z").as_double();
        wait_duration_ = this->get_parameter("wait_duration").as_double();
        max_horiz_speed_ = this->get_parameter("max_horiz_speed").as_double();
        climb_speed_ = this->get_parameter("climb_speed").as_double();
        descent_speed_ = this->get_parameter("descent_speed").as_double();

        // Publisher & Subscriber
        cmd_pub_ = this->create_publisher<geometry_msgs::msg::Twist>("/drone/cmd_vel", 10);
        odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
            "/drone/odometry", 10,
            std::bind(&WaypointMissionNode::odom_callback, this, std::placeholders::_1));

        // 20 Hz control loop
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(50),
            std::bind(&WaypointMissionNode::control_loop, this));

        state_start_time_ = this->now();

        RCLCPP_INFO(this->get_logger(), "=====================================================");
        RCLCPP_INFO(this->get_logger(), " Autonomous C++ Waypoint Mission Node Initialized");
        RCLCPP_INFO(this->get_logger(), " • Point 1: (%.1f, %.1f)", p1_x_, p1_y_);
        RCLCPP_INFO(this->get_logger(), " • Point 2: (%.1f, %.1f)", p2_x_, p2_y_);
        RCLCPP_INFO(this->get_logger(), " • Home:    (%.1f, %.1f)", home_x_, home_y_);
        RCLCPP_INFO(this->get_logger(), " • Altitude: %.1f m | Wait: %.1f s", flight_alt_, wait_duration_);
        RCLCPP_INFO(this->get_logger(), "=====================================================");
    }

private:
    void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg) {
        curr_x_ = msg->pose.pose.position.x;
        curr_y_ = msg->pose.pose.position.y;
        curr_z_ = msg->pose.pose.position.z;

        // Quaternion to yaw
        const auto &q = msg->pose.pose.orientation;
        double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
        double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
        curr_yaw_ = std::atan2(siny_cosp, cosy_cosp);

        odom_received_ = true;
    }

    void set_state(MissionState new_state, const std::string &state_name) {
        state_ = new_state;
        state_start_time_ = this->now();
        RCLCPP_INFO(this->get_logger(),
            "[STATE] ==> %-12s | Pos: (%5.2f, %5.2f, %4.2fm) | Yaw: %5.1f deg",
            state_name.c_str(), curr_x_, curr_y_, curr_z_, curr_yaw_ * 180.0 / M_PI);
    }

    double time_in_state() {
        return (this->now() - state_start_time_).seconds();
    }

    geometry_msgs::msg::Twist compute_velocity(double target_x, double target_y, double target_z, double &dist_h) {
        geometry_msgs::msg::Twist cmd;

        double dx_w = target_x - curr_x_;
        double dy_w = target_y - curr_y_;
        double dz_w = target_z - curr_z_;
        dist_h = std::hypot(dx_w, dy_w);

        // Vertical altitude control
        cmd.linear.z = std::clamp(1.2 * dz_w, -0.6, 1.0);

        // Desired yaw heading
        double desired_yaw = std::atan2(dy_w, dx_w);
        double yaw_err = desired_yaw - curr_yaw_;
        while (yaw_err > M_PI) yaw_err -= 2.0 * M_PI;
        while (yaw_err < -M_PI) yaw_err += 2.0 * M_PI;
        cmd.angular.z = std::clamp(1.5 * yaw_err, -1.0, 1.0);

        // Body frame translation
        double body_x = dx_w * std::cos(curr_yaw_) + dy_w * std::sin(curr_yaw_);
        double body_y = -dx_w * std::sin(curr_yaw_) + dy_w * std::cos(curr_yaw_);

        cmd.linear.x = std::clamp(1.0 * body_x, -max_horiz_speed_, max_horiz_speed_);
        cmd.linear.y = std::clamp(1.0 * body_y, -max_horiz_speed_, max_horiz_speed_);

        return cmd;
    }

    void control_loop() {
        if (!odom_received_) return;

        geometry_msgs::msg::Twist cmd;
        double t = time_in_state();
        double target_cruise_z = ground_z_ + flight_alt_;
        double dist_h = 0.0;

        switch (state_) {
            case MissionState::INIT:
                if (t > 1.0) set_state(MissionState::TAKEOFF_1, "TAKEOFF_1");
                break;

            case MissionState::TAKEOFF_1:
                if (curr_z_ < target_cruise_z - 0.15) {
                    cmd.linear.z = climb_speed_;
                } else {
                    set_state(MissionState::FLY_P1, "FLY_P1");
                }
                break;

            case MissionState::FLY_P1:
                cmd = compute_velocity(p1_x_, p1_y_, target_cruise_z, dist_h);
                if (dist_h < 0.30) {
                    RCLCPP_INFO(this->get_logger(), "Arrived at Point 1. Initiating landing descent...");
                    set_state(MissionState::LAND_P1, "LAND_P1");
                }
                break;

            case MissionState::LAND_P1:
                cmd = compute_velocity(p1_x_, p1_y_, curr_z_, dist_h);
                cmd.linear.z = descent_speed_;
                if (curr_z_ <= ground_z_ + 0.06 || t > 8.0) {
                    cmd = geometry_msgs::msg::Twist();
                    RCLCPP_INFO(this->get_logger(), "Touchdown at Point 1! Waiting 2 seconds on ground...");
                    set_state(MissionState::WAIT_P1, "WAIT_P1");
                }
                break;

            case MissionState::WAIT_P1:
                cmd = geometry_msgs::msg::Twist();
                if (t >= wait_duration_) {
                    RCLCPP_INFO(this->get_logger(), "Wait complete at Point 1. Taking off for Point 2...");
                    set_state(MissionState::TAKEOFF_2, "TAKEOFF_2");
                }
                break;

            case MissionState::TAKEOFF_2:
                if (curr_z_ < target_cruise_z - 0.15) {
                    cmd.linear.z = climb_speed_;
                } else {
                    set_state(MissionState::FLY_P2, "FLY_P2");
                }
                break;

            case MissionState::FLY_P2:
                cmd = compute_velocity(p2_x_, p2_y_, target_cruise_z, dist_h);
                if (dist_h < 0.35) {
                    RCLCPP_INFO(this->get_logger(), "Arrived at Point 2. Initiating landing descent...");
                    set_state(MissionState::LAND_P2, "LAND_P2");
                }
                break;

            case MissionState::LAND_P2:
                cmd = compute_velocity(p2_x_, p2_y_, curr_z_, dist_h);
                cmd.linear.z = descent_speed_;
                if (curr_z_ <= ground_z_ + 0.06 || t > 8.0) {
                    cmd = geometry_msgs::msg::Twist();
                    RCLCPP_INFO(this->get_logger(), "Touchdown at Point 2! Waiting 2 seconds on ground...");
                    set_state(MissionState::WAIT_P2, "WAIT_P2");
                }
                break;

            case MissionState::WAIT_P2:
                cmd = geometry_msgs::msg::Twist();
                if (t >= wait_duration_) {
                    RCLCPP_INFO(this->get_logger(), "Wait complete at Point 2. Taking off to Return Home...");
                    set_state(MissionState::TAKEOFF_3, "TAKEOFF_3");
                }
                break;

            case MissionState::TAKEOFF_3:
                if (curr_z_ < target_cruise_z - 0.15) {
                    cmd.linear.z = climb_speed_;
                } else {
                    set_state(MissionState::RETURN_HOME, "RETURN_HOME");
                }
                break;

            case MissionState::RETURN_HOME:
                cmd = compute_velocity(home_x_, home_y_, target_cruise_z, dist_h);
                if (dist_h < 0.25) {
                    RCLCPP_INFO(this->get_logger(), "Aligned above Pad A. Beginning final landing...");
                    set_state(MissionState::FINAL_LAND, "FINAL_LAND");
                }
                break;

            case MissionState::FINAL_LAND:
                cmd = compute_velocity(home_x_, home_y_, curr_z_, dist_h);
                cmd.linear.z = descent_speed_;
                if (curr_z_ <= ground_z_ + 0.06 || t > 8.0) {
                    cmd = geometry_msgs::msg::Twist();
                    RCLCPP_INFO(this->get_logger(), "=====================================================");
                    RCLCPP_INFO(this->get_logger(), " 🎉 MISSION ACCOMPLISHED! Safely landed back on Pad A.");
                    RCLCPP_INFO(this->get_logger(), "=====================================================");
                    set_state(MissionState::COMPLETE, "COMPLETE");
                }
                break;

            case MissionState::COMPLETE:
                cmd = geometry_msgs::msg::Twist();
                break;
        }

        cmd_pub_->publish(cmd);
    }

    // Config parameters
    double p1_x_, p1_y_;
    double p2_x_, p2_y_;
    double home_x_, home_y_;
    double flight_alt_;
    double ground_z_;
    double wait_duration_;
    double max_horiz_speed_;
    double climb_speed_;
    double descent_speed_;

    // ROS 2 communication
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::TimerBase::SharedPtr timer_;

    // State machine
    MissionState state_;
    rclcpp::Time state_start_time_;
    double curr_x_, curr_y_, curr_z_, curr_yaw_;
    bool odom_received_;
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<WaypointMissionNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}

