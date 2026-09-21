# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR
from legged_gym.envs.a1.a1_config import A1RoughCfg, A1RoughCfgPPO, A1PlaneCfg, A1RoughCfgTPPO
from .base.legged_robot import LeggedRobot
from .base.legged_robot_field import LeggedRobotField
from .base.robot_field_noisy import RobotFieldNoisy
from .base.go2_multi_gap_leap import Go2MultiGapLeap
from .base.go2_compact_multi_gap_teacher import Go2CompactMultiGapTeacher
from .a1.a1_config import A1RoughCfg, A1RoughCfgPPO
from .a1.a1_field_config import A1FieldCfg, A1FieldCfgPPO
from .a1.a1_field_distill_config import A1FieldDistillCfg, A1FieldDistillCfgPPO
from .go1.go1_field_config import Go1FieldCfg, Go1FieldCfgPPO
from .go1.go1_field_distill_config import Go1FieldDistillCfg, Go1FieldDistillCfgPPO
from .go2.go2_config import Go2RoughCfg, Go2RoughCfgPPO
from .go2.go2_leap_config import Go2LeapCfg, Go2LeapCfgPPO
from .go2.go2_jump_config import Go2JumpCfg, Go2JumpCfgPPO
from .go2.go2_tilt_config import Go2TiltCfg, Go2TiltCfgPPO
from .go2.go2_field_config import Go2FieldCfg, Go2FieldCfgPPO
from .go2.go2_stairsup_config import Go2StairsupCfg, Go2StairsupCfgPPO
from .go2.go2_distill_config import Go2DistillCfg, Go2DistillCfgPPO
from .go2.go2_leap_distill_config import Go2LeapDistillCfg, Go2LeapDistillCfgPPO
from .go2.go2_jump_distill_config import Go2JumpDistillCfg, Go2JumpDistillCfgPPO
from .go2.go2_multi_gap_leap_config import Go2MultiGapLeapCfg, Go2MultiGapLeapCfgPPO
from .go2.go2_multi_gap_leap_teacher_config import (
    Go2MultiGapLeapTeacherCfg,
    Go2MultiGapLeapTeacherCfgPPO,
)
from .go2.go2_compact_multi_gap_teacher_config import (
    Go2CompactTeacher2G100Cfg,
    Go2CompactTeacher2G100CfgPPO,
    Go2CompactTeacher2G080Cfg,
    Go2CompactTeacher2G080CfgPPO,
    Go2CompactTeacher2G060Cfg,
    Go2CompactTeacher2G060CfgPPO,
    Go2CompactTeacher2G040Cfg,
    Go2CompactTeacher2G040CfgPPO,
    Go2CompactTeacher3G040Cfg,
    Go2CompactTeacher3G040CfgPPO,
    Go2CompactTeacher4G040Cfg,
    Go2CompactTeacher4G040CfgPPO,
    Go2CompactTeacher4G040RandCfg,
    Go2CompactTeacher4G040RandCfgPPO,
    Go2CompactTeacher3G040RandCfg,
    Go2CompactTeacher3G040RandCfgPPO,
    Go2CompactTeacher3GVariableSpacingRandCfg,
    Go2CompactTeacher3GVariableSpacingRandCfgPPO,
)
from .go2.go2_compact_multi_gap_ttbe_config import (
    Go2CompactMultiGapTTBECfg,
    Go2CompactMultiGapTTBECfgPPO,
)
from .go2.go2_compact_reactive_student_config import (
    Go2CompactReactiveStudentCfg,
    Go2CompactReactiveStudentCfgPPO,
)
from .a1.a1_leap_config import A1LeapCfg, A1LeapCfgPPO


import os
import importlib

from legged_gym.utils.task_registry import task_registry

task_registry.register( "a1", LeggedRobot, A1RoughCfg(), A1RoughCfgPPO() )
task_registry.register( "go1_field", LeggedRobot, Go1FieldCfg(), Go1FieldCfgPPO())
task_registry.register( "go1_distill", LeggedRobot, Go1FieldDistillCfg(), Go1FieldDistillCfgPPO())
task_registry.register( "go2", LeggedRobot, Go2RoughCfg(), Go2RoughCfgPPO() )
task_registry.register( "go2_field", RobotFieldNoisy, Go2FieldCfg(), Go2FieldCfgPPO() )
task_registry.register( "go2_leap", LeggedRobotField, Go2LeapCfg(), Go2LeapCfgPPO() )
task_registry.register( "go2_jump", LeggedRobotField, Go2JumpCfg(), Go2JumpCfgPPO() )
task_registry.register( "go2_tilt", LeggedRobotField, Go2TiltCfg(), Go2TiltCfgPPO() )
task_registry.register( "go2_stairsup", LeggedRobotField, Go2StairsupCfg(), Go2StairsupCfgPPO() )
task_registry.register( "go2_distill", RobotFieldNoisy, Go2DistillCfg(), Go2DistillCfgPPO() )
task_registry.register( "go2_leap_distill", RobotFieldNoisy, Go2LeapDistillCfg(), Go2LeapDistillCfgPPO() )
task_registry.register( "go2_jump_distill", RobotFieldNoisy, Go2JumpDistillCfg(), Go2JumpDistillCfgPPO() )
task_registry.register(
    "go2_multi_gap_leap",
    Go2MultiGapLeap,
    Go2MultiGapLeapCfg(),
    Go2MultiGapLeapCfgPPO(),
)
task_registry.register(
    "go2_multi_gap_leap_teacher",
    LeggedRobotField,
    Go2MultiGapLeapTeacherCfg(),
    Go2MultiGapLeapTeacherCfgPPO(),
)
task_registry.register(
    "go2_compact_teacher_2g_s100",
    Go2CompactMultiGapTeacher,
    Go2CompactTeacher2G100Cfg(),
    Go2CompactTeacher2G100CfgPPO(),
)
task_registry.register(
    "go2_compact_teacher_2g_s080",
    Go2CompactMultiGapTeacher,
    Go2CompactTeacher2G080Cfg(),
    Go2CompactTeacher2G080CfgPPO(),
)
task_registry.register(
    "go2_compact_teacher_2g_s060",
    Go2CompactMultiGapTeacher,
    Go2CompactTeacher2G060Cfg(),
    Go2CompactTeacher2G060CfgPPO(),
)
task_registry.register(
    "go2_compact_teacher_2g_s040",
    Go2CompactMultiGapTeacher,
    Go2CompactTeacher2G040Cfg(),
    Go2CompactTeacher2G040CfgPPO(),
)
task_registry.register(
    "go2_compact_teacher_3g_s040",
    Go2CompactMultiGapTeacher,
    Go2CompactTeacher3G040Cfg(),
    Go2CompactTeacher3G040CfgPPO(),
)
task_registry.register(
    "go2_compact_teacher_3g_s040_rand",
    Go2CompactMultiGapTeacher,
    Go2CompactTeacher3G040RandCfg(),
    Go2CompactTeacher3G040RandCfgPPO(),
)
task_registry.register(
    "go2_compact_teacher_3g_variable_rand",
    Go2CompactMultiGapTeacher,
    Go2CompactTeacher3GVariableSpacingRandCfg(),
    Go2CompactTeacher3GVariableSpacingRandCfgPPO(),
)
task_registry.register(
    "go2_compact_multi_gap_ttbe_v1",
    Go2MultiGapLeap,
    Go2CompactMultiGapTTBECfg(),
    Go2CompactMultiGapTTBECfgPPO(),
)
task_registry.register(
    "go2_compact_reactive_student_v1",
    Go2MultiGapLeap,
    Go2CompactReactiveStudentCfg(),
    Go2CompactReactiveStudentCfgPPO(),
)
task_registry.register( "a1_leap", LeggedRobotField, A1LeapCfg(), A1LeapCfgPPO() )

# Python identifiers cannot start with a digit, but importlib can load the
# explicitly requested 1_go2_leap_distill_config.py module.
_go2_leap_distill_v1 = importlib.import_module(
    "legged_gym.envs.go2.1_go2_leap_distill_config"
)
task_registry.register(
    "go2_leap_distill_v1",
    RobotFieldNoisy,
    _go2_leap_distill_v1.Go2LeapDistillV1Cfg(),
    _go2_leap_distill_v1.Go2LeapDistillV1CfgPPO(),
)

from .go2.go2_leap_distill_ttbe_config import (
    Go2LeapDistillTTBECfg,
    Go2LeapDistillTTBECfgPPO,
)
task_registry.register(
    "go2_leap_distill_ttbe_v1",
    RobotFieldNoisy,
    Go2LeapDistillTTBECfg(),
    Go2LeapDistillTTBECfgPPO(),
)

from .go2.go2_compact_two_gap_ttbe_config import (
    Go2CompactTwoGapTTBECfg,
    Go2CompactTwoGapTTBECfgPPO,
)
task_registry.register(
    "go2_compact_two_gap_ttbe_v1",
    Go2MultiGapLeap,
    Go2CompactTwoGapTTBECfg(),
    Go2CompactTwoGapTTBECfgPPO(),
)

from .go2.go2_compact_two_gap_student_config import (
    Go2CompactTwoGapStudentCfg,
    Go2CompactTwoGapStudentCfgPPO,
)
task_registry.register(
    "go2_compact_two_gap_student_v2",
    Go2MultiGapLeap,
    Go2CompactTwoGapStudentCfg(),
    Go2CompactTwoGapStudentCfgPPO(),
)

from .go2.go2_compact_two_gap_reactive_student_config import (
    Go2CompactTwoGapReactiveStudentCfg,
    Go2CompactTwoGapReactiveStudentCfgPPO,
)
task_registry.register(
    "go2_compact_two_gap_reactive_student_v1",
    Go2MultiGapLeap,
    Go2CompactTwoGapReactiveStudentCfg(),
    Go2CompactTwoGapReactiveStudentCfgPPO(),
)

from .go2.go2_compact_two_gap_privileged_teacher_config import (
    Go2CompactTwoGapPrivilegedTeacherCfg,
    Go2CompactTwoGapPrivilegedTeacherCfgPPO,
)
task_registry.register(
    "go2_compact_two_gap_privileged_teacher_v1",
    Go2MultiGapLeap,
    Go2CompactTwoGapPrivilegedTeacherCfg(),
    Go2CompactTwoGapPrivilegedTeacherCfgPPO(),
)



## The following tasks are for the convinience of opensource
from .a1.a1_remote_config import A1RemoteCfg, A1RemoteCfgPPO
task_registry.register( "a1_remote", LeggedRobot, A1RemoteCfg(), A1RemoteCfgPPO() )
from .go1.go1_remote_config import Go1RemoteCfg, Go1RemoteCfgPPO
task_registry.register( "go1_remote", LeggedRobot, Go1RemoteCfg(), Go1RemoteCfgPPO() )
