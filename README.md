# Robotics Planning Navigation (RPN)

This repository contains assignments for the **Robotics Planning and Navigation** course. It includes implementations of:

1. **Rapidly-exploring Random Tree (RRT)** for holonomic and non-holonomic robots.
2. **Sampling-based Model Predictive Control (MPC) using MPPI**.
3. **Trajectory modeling with Bernstein polynomials** for non-holonomic robots.

---

## Repository Structure

### Assignment 1: RRT
- **Holonomic Robot:** RRT path planning for a holonomic robot avoiding obstacles and radio blackout zones.
- **Non-Holonomic Robot:** RRT path planning for a differential-drive non-holonomic robot.
- **Environment Setup:** PyBullet-based simulated environment including obstacle management.

### Assignment 2: MPC & Bernstein Polynomials
- **Section 1 – Sampling-based MPC (MPPI):**  
  Implementation of a model predictive controller for a unicycle vehicle with constraints on velocity, angular velocity, acceleration, angular acceleration, lane boundaries, and obstacle avoidance.  
  Includes plots of velocity, angular velocity, acceleration, and angular acceleration over time.
  
- **Section 2 – Bernstein Polynomial Trajectory Fitting:**  
  Trajectory modeling for non-holonomic robots using Bernstein polynomials, with waypoint planning, obstacle avoidance, and simulation videos for different start/goal configurations.


