// A compiled model the user can open. The strings are borrowed from argv, the label is owned.
#pragma once

#include "core/buffer.h"

struct model { struct wide label; char *binary, *directory; };
