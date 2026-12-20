// Önizleme: takım kafası yakın plan (vuruş anı, sensör panelde), panelin bir parçasıyla.
include <../lib.scad>
use <../assembly.scad>
head_printed(false, "strike");
head_bought(false, "strike");
color("dimgray") translate([-pitch, -pitch / 2, -panel_t]) cube([pitch * 2, pitch * 2, panel_t]);
