#pragma once

#include "app/AppOptions.h"

namespace mdojo {

// Owns the whole runtime: mGFX engine, XR tracking, recording, gameplay.
// One instance per process. run() blocks until exit and returns the
// process exit code.
class DojoApp {
public:
    explicit DojoApp(AppOptions options);
    int run();

private:
    AppOptions m_options;
};

}  // namespace mdojo
