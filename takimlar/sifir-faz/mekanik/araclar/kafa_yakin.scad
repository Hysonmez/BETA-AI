// Önizleme: kafa yakın plan, vuruş anı.
include <../lib.scad>
use <../assembly.scad>
head_printed("strike");
head_bought("strike");
color("dimgray") translate([-pitch * 2, -pitch * 2, -panel_t]) cube([pitch * 2 * 2, pitch * 2 * 2, panel_t]);
