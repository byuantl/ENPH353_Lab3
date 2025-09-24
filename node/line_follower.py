#!/usr/bin/env python3
"""
This node subscribes to a camera image topic, processes the feed to detect
a blue line, and applies PID control to follow the line. The robot's angular
velocity is adjusted using the PID output based on the line's position 
relative position to the center of the image.

@author Bowen Yuan
@version 1.0
@date 2025-09-24
"""

import rospy
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2
import numpy as np

class LineFollowerPID:
	"""
    This class subscribes to an image topic, processes the image to find
    the blue line, and publishes velocity commands based on PID control
    """

	def __init__(self):
		"""
        Sets up the speed, PID coefficients, and the dot that labels the line.
        Initializes CvBridge for converting the ROS feed to OpenCV, and subscribes 
        to the camera image topic. Publishes velocity commands to control the robot.
        """

		rospy.init_node('line_follower_pid', anonymous=True)

		self.vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)

		self.bridge = CvBridge()

		self.image_sub = rospy.Subscriber('/rrbot/camera1/image_raw', Image, self.process_image)

		self.cmd_vel = Twist()
		
		self.speed = 0.2

		# PID coefficients
		self.Kp = 0.01   # Proportional gain
		self.Ki = 0.0  # Integral gain
		self.Kd = 0.01  # Derivative gain

		# PID terms
		self.prev_error = 0
		self.integral = 0

		# Initial centroid coordinates
		self.prev_cx = 0
		self.prev_cy = 0
		
		# Circle constants
		self.circle_radius = 10
		self.circle_color = (0,0,255) #red
		self.filled = -1
        
	def process_image(self, msg):
		"""
        This function triggers every time a new image message is received.
        It processes the image to detect the blue line, calculates the PID 
        control output, and publishes the velocity command to follow the line.
        
        @param msg The incoming image message from the camera feed.
        """
		# Convert ROS image to OpenCV image
		cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
		height = cv_image.shape[0]
		width = cv_image.shape[1]
		
		# Binary threshold all blue pixels
		_, binary = cv2.threshold(cv_image[:,:,2], 100, 255, cv2.THRESH_BINARY_INV)

		contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

		if contours:
			largest_contour = max(contours, key=cv2.contourArea)

			# Centroid of largest contour
			M = cv2.moments(largest_contour)
			if M['m00'] != 0:
				cx = int(M['m10'] / M['m00'])
				cy = int(M['m01'] / M['m00'])
				self.prev_cx = cx
				self.prev_cy = cy
			else:
				# Fallback to last centroid
				cx, cy = self.prev_cx, self.prev_cy

			move_cmd = Twist()

			error = cx - (width / 2)

			self.integral += error

			derivative = error - self.prev_error

			pid_output = self.Kp * error + self.Ki * self.integral + self.Kd * derivative

			self.cmd_vel.linear.x = self.speed
			self.cmd_vel.angular.z = -pid_output

			self.vel_pub.publish(self.cmd_vel)

			self.prev_error = error
			
			cv2.circle(binary,(cx,cy), self.circle_radius, self.circle_color, self.filled)

		# Display centroid on detected line
		cv2.imshow("Line Detection", binary)
		cv2.waitKey(1)


if __name__ == '__main__':
	"""
    Creates an instance of the LineFollowerPID class and runs the ROS event loop.
    """
	try:
		line_follower_pid = LineFollowerPID()
		rospy.spin()
	except rospy.ROSInterruptException:
		pass
