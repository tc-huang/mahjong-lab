"""Run a vector environment in one Python environment and drive it from another.

The server (server.py) runs where the simulator is installed, the client
(client.py) where the policy is; protocol.py is the wire format both import.
Neither side imports the other's packages, so LeRobot and Isaac Lab, whose
pins conflict, each keep their own environment.
"""
