// Replication shim: include/common_lib.h includes <fast_lio/Pose6D.h> (left over from FAST-LIO2), but this
// package generates the message as imm_lio/Pose6D. Map the old name onto the generated one.
#pragma once
#include <imm_lio/Pose6D.h>
namespace fast_lio { typedef imm_lio::Pose6D Pose6D; }
