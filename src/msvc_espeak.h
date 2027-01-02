// Put before every file of espeak-ng with Microsoft's compiler, which doesn't know __has_include_next and, from Visual
// Studio 2026 on, stops at it: there is no next file, and espeak-ng has what it needs for that.
#pragma once
#ifndef __has_include_next
#define __has_include_next(file) 0
#endif
