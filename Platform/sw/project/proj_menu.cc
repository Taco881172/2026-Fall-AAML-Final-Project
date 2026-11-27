#include "proj_menu.h"

#include "platform_test.h"
#include "menu.h"

#include <stdio.h>

// Temporary: checks that newlib float formatting works (.sbss cleared).
void do_float_test(void) {
  volatile float a = 0.076653f;
  volatile float b = 0.204408f;
  printf("float: %.6f %.6f\n", a, b);
}

namespace {

const MenuItem kLabItems[] = {
    MENU_ITEM('a', "Basic platform tests", platform_test),
    MENU_ITEM('f', "float printf test", do_float_test),
    MENU_END,
};

const Menu kLabMenu = {
    "Lab 0: Basic Platform Tests",
    "lab0",
    kLabItems,
};

}  // namespace

void lab_menu_run(void) { menu_run(&kLabMenu); }
