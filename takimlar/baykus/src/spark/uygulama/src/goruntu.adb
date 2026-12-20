with Ada.Calendar;
with Ada.Streams.Stream_IO; use Ada.Streams.Stream_IO;
with Interfaces;            use Interfaces;
with GID;

package body Goruntu is

   procedure Oku (Yol : String; Veri : out Bayt_Erisim; En, Boy : out Positive) is
      F    : File_Type;
      Tan  : GID.Image_Descriptor;
      Sonraki : Ada.Calendar.Day_Duration;
   begin
      Open (F, In_File, Yol);
      GID.Load_Image_Header (Tan, Stream (F).all, try_tga => False);
      En := GID.Pixel_Width (Tan);
      Boy := GID.Pixel_Height (Tan);
      Veri := new Drone_Spark.On_Isleme.Bayt_Dizisi (0 .. En * Boy * 3 - 1);
      declare
         Ix : Natural := 0;
         B  : Drone_Spark.On_Isleme.Bayt_Dizisi renames Veri.all;
         Yuks : constant Positive := Boy;
         Gen  : constant Positive := En;

         procedure Set_X_Y (X, Y : Natural) is
         begin
            --  GID'de y = 0 alt satırdır
            Ix := 3 * (X + Gen * (Yuks - 1 - Y));
         end Set_X_Y;

         procedure Put_Pixel (R, G, Bl : Unsigned_8; A : Unsigned_8) is
            pragma Unreferenced (A);
         begin
            if Ix + 2 <= B'Last then
               B (Ix) := R;
               B (Ix + 1) := G;
               B (Ix + 2) := Bl;
            end if;
            Ix := Ix + 3;
         end Put_Pixel;

         procedure Geri_Bildirim (Yuzde : Natural) is null;

         procedure Yukle is new GID.Load_Image_Contents
           (Primary_Color_Range => Unsigned_8, Set_X_Y => Set_X_Y, Put_Pixel => Put_Pixel,
            Feedback => Geri_Bildirim, mode => GID.fast);
      begin
         Yukle (Tan, Sonraki);
      end;
      Close (F);
   exception
      when others =>
         if Is_Open (F) then
            Close (F);
         end if;
         raise;
   end Oku;

   procedure Boyut_Oku (Yol : String; En, Boy : out Positive) is
      F   : File_Type;
      Tan : GID.Image_Descriptor;
   begin
      Open (F, In_File, Yol);
      GID.Load_Image_Header (Tan, Stream (F).all, try_tga => False);
      En := GID.Pixel_Width (Tan);
      Boy := GID.Pixel_Height (Tan);
      Close (F);
   end Boyut_Oku;

   procedure Serbest (Veri : in out Bayt_Erisim) is
   begin
      Tampon.Serbest (Veri);
   end Serbest;

end Goruntu;
