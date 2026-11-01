# Copyright 2026 HUANG TZU-CHUN
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run a vector environment in one Python environment and drive it from another.

The server (server.py) runs where the simulator is installed, the client
(client.py) where the policy is; protocol.py is the wire format both import.
Neither side imports the other's packages, so LeRobot and Isaac Lab, whose
pins conflict, each keep their own environment.
"""
