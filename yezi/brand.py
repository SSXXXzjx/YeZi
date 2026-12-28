"""Terminal-sized views of the three-leaf logo."""

LEAF_GREEN = "#16B978"
LEAF_GREEN_256 = "color(36)"
SLOGAN = "一叶一世界"

LEAF_LOGO = """\
##**
########*          *##
##### ####*     *## ##
 ##### ####*   ## ###*
  #####* ###   # ###*
   *##### ##    *  **#####
     *#### *   *#### ####*
        *##  *### ######*
             ## ######*
              ####**"""

COMPACT_LEAF_LOGO = """\
##*
######*     *##
 ### ###  *# ##
  ### ##  # #*
   *## *    *#####
      *  *## ####*
          ####*"""

LEAF_LOGOS = tuple(
    (max(map(len, logo.splitlines())), logo)
    for logo in (LEAF_LOGO, COMPACT_LEAF_LOGO)
)
