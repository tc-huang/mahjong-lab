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

"""What cloud/vast/vast.py runs, one concern a module. None knows any job: a
task declares what it needs in its yaml (cloud/README.md).

    store    an instance's state on this machine
    api      vast.ai's REST API
    offers   which offers pass the filters, and renting one
    package  what goes to the host: the code, the task's scripts, its secrets
    host     ssh, and bringing a rented instance up
    launch   launch: the steps above in order
    follow   staying with a run until it ends, and checking its results

The guide is cloud/README.md.
"""
