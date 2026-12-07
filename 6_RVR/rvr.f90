program rvr
 use local_rvr, only: require, prepare_fields, project_row, combine_rows
 implicit none
 character(*),parameter::usage='Usage: rvr prepare|project|combine [projection.nml] [row [kz_index] | --keep-intermediates]'
 character(*),parameter::installed='/build/local/rvr',control='work/RVR/projection.nml'
 character(4096)::command,path,arg,exe
 integer::argc,row,k,ios,first,pos
 logical::keep,exists,use_default
 argc=command_argument_count()
 call require(argc>=1,usage)
 call get_command_argument(1,command)
 call get_command_argument(2,arg)
 inquire(file=arg,exist=exists)
 if(command=='--help' .or. (argc==2 .and. arg=='--help' .and. .not.exists)) then
  print '(a)',usage,'Default control file: ../'//control//' (relative to the repository root).'
  stop
 endif
 first=2
 use_default=argc==1
 if(argc>=2) then
  use_default=.not.exists .and. ((command=='project' .and. len_trim(arg)>0 .and. verify(trim(arg),'0123456789')==0) &
              .or. (command=='combine' .and. arg=='--keep-intermediates'))
 endif
 if(use_default) then
  inquire(file='6_RVR/rvr.f90',exist=exists)
  if(exists) then
   path='../'//control
  else
   ! In the installed layout, build and work are siblings.
   call get_command_argument(0,exe)
   if(exe(1:1)/='/') exe='./'//trim(exe)
   pos=index(trim(exe),installed,back=.true.)
   call require(pos>0 .and. pos+len(installed)-1==len_trim(exe),'Run from the repository root or supply projection.nml')
   path=exe(:pos)//control
  endif
 else
  path=arg
  first=3
 endif
 select case(trim(command))
 case('prepare')
  call require(argc<first,usage)
  call prepare_fields(trim(path))
 case('project')
  call require(argc<=first+1,usage)
  row=0;k=0
  if(argc>=first) then
   call get_command_argument(first,arg);read(arg,*,iostat=ios) row
   call require(ios==0,'Invalid row');call require(row>=1,'Row must be positive')
  endif
  if(argc==first+1) then
   call get_command_argument(first+1,arg);read(arg,*,iostat=ios) k
   call require(ios==0,'Invalid kz index');call require(k>=1,'kz index must be positive')
  endif
  call project_row(trim(path),row,k,k)
 case('combine')
  call require(argc<=first,usage)
  keep=argc==first
  if(keep) then
   call get_command_argument(first,arg)
   call require(arg=='--keep-intermediates','Unknown combine option')
  endif
  call combine_rows(trim(path),keep)
 case default
  call require(.false.,'Unknown rvr command: '//trim(command))
 end select
end program
